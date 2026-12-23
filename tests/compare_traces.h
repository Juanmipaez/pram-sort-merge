/* Two CREW MERGE traces of the same merge must agree on p, the pivots, V and
 * every Q(i); which threads ran the processors may differ. */
#ifndef TEST_COMPARE_TRACES_H
#define TEST_COMPARE_TRACES_H

#include "crew_trace.h"
#include "gen.h"

/* got: the trace under test; want: the reference (crew_merge_omp). */
static void compare_traces(const CrewTrace *got, const CrewTrace *want, const char *what)
{
    CHECK(got->p == want->p && got->copy == want->copy && got->r == want->r
              && got->s == want->s,
          "%s", what);
    if (got->p != want->p || got->copy || want->copy)
        return;
    int p = got->p;
    CHECK(got->ca == want->ca && got->cb == want->cb, "%s", what);
    for (int i = 1; i <= p - 1; i++)
        CHECK(got->pa[i] == want->pa[i] && got->pb[i] == want->pb[i], "%s i=%d", what, i);
    for (int k = 1; k <= 2 * p - 2; k++)
        CHECK(got->v[k].value == want->v[k].value && got->v[k].k == want->v[k].k
                  && got->v[k].origin == want->v[k].origin,
              "%s V[%d]", what, k);
    for (int i = 1; i <= p + 1; i++)
        CHECK(got->qx[i] == want->qx[i] && got->qy[i] == want->qy[i],
              "%s Q(%d) = (%zu, %zu), want (%zu, %zu)", what, i, got->qx[i], got->qy[i],
              want->qx[i], want->qy[i]);
}

#endif
