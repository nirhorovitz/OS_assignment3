#include "types.h"
#include "riscv.h"
#include "defs.h"
#include "param.h"
#include "memlayout.h"
#include "spinlock.h"
#include "proc.h"

uint64
sys_exit(void)
{
  int n;
  argint(0, &n);
  exit(n);
  return 0;  // not reached
}

uint64
sys_getpid(void)
{
  return myproc()->pid;
}

uint64
sys_fork(void)
{
  return fork();
}

uint64
sys_wait(void)
{
  uint64 p;
  argaddr(0, &p);
  return wait(p);
}

uint64
sys_sbrk(void)
{
  uint64 addr;
  int n;

  argint(0, &n);
  addr = myproc()->sz;
  if(growproc(n) < 0)
    return -1;
  return addr;
}

uint64
sys_sleep(void)
{
  int n;
  uint ticks0;

  argint(0, &n);
  acquire(&tickslock);
  ticks0 = ticks;
  while(ticks - ticks0 < n){
    if(killed(myproc())){
      release(&tickslock);
      return -1;
    }
    sleep(&ticks, &tickslock);
  }
  release(&tickslock);
  return 0;
}

uint64
sys_kill(void)
{
  int pid;

  argint(0, &pid);
  return kill(pid);
}

// return how many clock tick interrupts have occurred
// since start.
uint64
sys_uptime(void)
{
  uint xticks;

  acquire(&tickslock);
  xticks = ticks;
  release(&tickslock);
  return xticks;
}

// sys_flip_display: zero-copy page flip.
//
// Syscall argument 0: user virtual address of a page-aligned buffer
// that is exactly GPU_FB_PAGES (300) * PGSIZE bytes (i.e. 640x480x4 =
// 1,228,800 bytes).  The buffer must already be fully mapped in the
// calling process's address space.
uint64
sys_flip_display(void)
{
  uint64 buf;
  argaddr(0, &buf);

  // Argument validation: page-aligned, non-zero, range fits.
  if(buf == 0 || (buf % PGSIZE) != 0)
    return -1;
  uint64 end = buf + (uint64)GPU_FB_PAGES * PGSIZE;
  if(end < buf || end > MAXVA)
    return -1;

  struct proc *p = myproc();

  // Walk the user's page table page-by-page.  We cannot just hand
  // (uint64)buf to the device: a contiguous range of user virtual
  // addresses is generally NOT contiguous in physical memory, so the
  // device's backing list must enumerate each physical page on its own.
  //
  // walkaddr() also enforces the spec's "mapped with user permission"
  // check: it returns 0 unless the PTE is valid AND has PTE_U set.
  uint64 pas[GPU_FB_PAGES];
  for(int i = 0; i < GPU_FB_PAGES; i++){
    uint64 va = buf + (uint64)i * PGSIZE;
    uint64 pa = walkaddr(p->pagetable, va);
    if(pa == 0)
      return -1;
    pas[i] = pa;
  }

  if(virtio_gpu_flip(pas, GPU_FB_PAGES) != 0)
    return -1;
  return 0;
}

// sys_map_display: map the GPU's kernel framebuffer pages (fb[]) directly
// into the calling process's address space with PTE_U|PTE_R|PTE_W.
//
// Syscall argument 0: desired user virtual address (must be page-aligned).
//   Pass 0 to let the kernel auto-select the next available VA above p->sz.
//
// Returns the mapped virtual address on success, (uint64)-1 on failure.
uint64
sys_map_display(void)
{
  uint64 addr;
  argaddr(0, &addr);

  struct proc *p = myproc();

  // Only one fb mapping per process.
  if(p->fb_va != 0)
    return -1;

  const uint64 span = (uint64)GPU_FB_PAGES * PGSIZE;
  uint64 va;

  if(addr == 0){
    // Auto-select: park the mapping at the first page-aligned VA strictly
    // above p->sz. xv6 only uses [0, p->sz) for the user heap, so anything
    // at or above PGROUNDUP(p->sz) is free in the user pagetable below
    // TRAPFRAME.
    va = PGROUNDUP(p->sz);
    if(va == 0 || va + span > TRAPFRAME)
      return -1;
  } else {
    if(addr % PGSIZE != 0)
      return -1;
    if(addr + span < addr)              // overflow
      return -1;
    if(addr + span > TRAPFRAME)         // would clobber trapframe/trampoline
      return -1;

    // Collision check: every page in [addr, addr+span) must currently be
    // unmapped in the user page table.
    for(uint64 a = addr; a < addr + span; a += PGSIZE){
      pte_t *pte = walk(p->pagetable, a, 0);
      if(pte && (*pte & PTE_V))
        return -1;
    }
    va = addr;
  }

  // Install one PTE per kernel framebuffer page.  PTE_U makes the page
  // reachable from user mode; PTE_R|PTE_W lets the user draw pixels
  // directly into the kernel-owned fb[] pages.
  for(int i = 0; i < GPU_FB_PAGES; i++){
    void *pa = virtio_gpu_fb_page(i);
    if(pa == 0 ||
       mappages(p->pagetable, va + (uint64)i * PGSIZE, PGSIZE,
                (uint64)pa, PTE_U | PTE_R | PTE_W) != 0){
      // Roll back any partial mapping.  do_free=0: the fb pages are
      // kernel-owned and must not be returned to kalloc's freelist.
      if(i > 0)
        uvmunmap(p->pagetable, va, i, 0);
      return -1;
    }
  }

  p->fb_va = va;
  p->fb_pages = GPU_FB_PAGES;
  return va;
}
