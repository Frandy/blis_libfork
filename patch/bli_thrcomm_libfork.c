/*
   BLIS thrcomm implementation for libfork backend.
   Uses BLIS's built-in atomic barrier (same as OpenMP non-tree path).
*/

#include "blis.h"

#ifdef BLIS_ENABLE_LIBFORK

void bli_thrcomm_init_libfork( dim_t n_threads, thrcomm_t* comm )
{
    if ( comm == NULL ) return;

    comm->sent_object             = NULL;
    comm->n_threads               = n_threads;
    comm->ti                      = BLIS_LIBFORK;
    comm->barrier_sense           = 0;
    comm->barrier_threads_arrived = 0;
}

void bli_thrcomm_cleanup_libfork( thrcomm_t* comm )
{
    // No dynamic resources to free (using atomic barrier, not tree barrier)
    return;
}

void bli_thrcomm_barrier_libfork( dim_t t_id, thrcomm_t* comm )
{
    bli_thrcomm_barrier_atomic( t_id, comm );
}

#endif
