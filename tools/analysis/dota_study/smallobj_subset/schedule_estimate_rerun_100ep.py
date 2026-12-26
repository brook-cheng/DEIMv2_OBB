"""Brute-force schedule estimate for rerunning 6 schemes for E epochs on 3 usable GPUs.

Assumptions: start now; 3 GPUs free (stop d2_redhf + d3_qrefiner); redhf uses 2 GPUs (DDP bs4);
other 5 jobs use 1 GPU; all single jobs can run on any of the 3 GPUs (memory check separately).
"""
import itertools

# measured hours per epoch (from 168 logs / elapsed)
PER_EPOCH = {
    "baseline": 20.1188889 / 50,
    "d1_sch1": 31.7258333 / 50,
    "d1_sch2": 35.1197222 / 50,
    "tiny": 21.8597222 / 50,
    "qrefiner": 3.7813889 / 8,
}
REDHF_PER_EPOCH = 23.4575 / 33  # 2 GPUs, hours per epoch (wall on both ranks)
SINGLE = list(PER_EPOCH)


def makespan(E):
    dur = {k: v * E for k, v in PER_EPOCH.items()}
    R = REDHF_PER_EPOCH * E
    best = None
    # choose which 2 of 3 GPUs host redhf; brute force assignment of singles to gpus + before/after subset on redhf pair
    for red_pair in [(0, 1), (0, 2), (1, 2)]:
        third = ({0, 1, 2} - set(red_pair)).pop()
        for assign in itertools.product([0, 1, 2], repeat=len(SINGLE)):
            for mask in range(1 << sum(1 for g in assign if g in red_pair)):
                # mask picks which of the jobs on the redhf-pair gpus are "before"
                pre = {0: 0.0, 1: 0.0, 2: 0.0}
                after = {0: 0.0, 1: 0.0, 2: 0.0}
                bit = 0
                for job, g in zip(SINGLE, assign):
                    if g == third:
                        after[3] = after.get(3, 0.0) + dur[job]  # third is never redhf
                    elif (mask >> bit) & 1:
                        pre[g] += dur[job]
                        bit += 1
                    else:
                        after[g] += dur[job]
                        bit += 1
                s = max(pre[red_pair[0]], pre[red_pair[1]])
                rf = s + R
                t_pair = max(rf + after[red_pair[0]], rf + after[red_pair[1]])
                t_third = after.get(3, 0.0)
                T = max(t_pair, t_third, s)
                if best is None or T < best[0]:
                    best = (T, red_pair, assign, mask, s, rf, t_third, t_pair)
    return best, R


if __name__ == "__main__":
    print("per-epoch hours:", {k: round(v, 4) for k, v in PER_EPOCH.items()}, "redhf", round(REDHF_PER_EPOCH, 4))
    for E in [100, 95, 90, 88, 85, 82, 80, 78, 75, 72, 70, 68, 65, 62, 60, 58, 55, 52, 50]:
        best, R = makespan(E)
        T, red_pair, assign, mask, s, rf, t_third, t_pair = best
        print(f"E={E:3d}: min makespan={T:6.1f}h ({T/24:4.2f}d) | redhf pair={red_pair} R={R:.1f}h start={s:.1f} end={rf:.1f} "
              f"third_done={t_third:.1f} pair_done={t_pair:.1f} | assign={dict(zip(SINGLE, assign))}")
