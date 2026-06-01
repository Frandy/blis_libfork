/*
   BLIS thrcomm functions for libfork backend.

   libfork doesn't provide a built-in barrier, so we reuse BLIS's own
   atomic barrier (same as OpenMP non-tree barrier).
*/

#ifndef BLIS_THRCOMM_LIBFORK_H
#define BLIS_THRCOMM_LIBFORK_H

#ifdef BLIS_ENABLE_LIBFORK

void bli_thrcomm_init_libfork( dim_t nt, thrcomm_t* comm );
void bli_thrcomm_cleanup_libfork( thrcomm_t* comm );
void bli_thrcomm_barrier_libfork( dim_t tid, thrcomm_t* comm );

#endif

#endif
