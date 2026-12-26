"""Schedule estimate with 4 usable GPUs (GPU0/1 32GB, GPU2 26.3GiB, private 4080S 32GB)."""
import itertools

PER_EPOCH = {
    "baseline": 20.1188889 / 50,   # h/epoch, measured
    "d1_sch1": 31.7258333 / 50,
    "d1_sch2": 35.1197222 / 50,
    "tiny": 21.8597222 / 50,
    "qrefiner": 3.7813889 / 8,
}
REDHF_PER_EPOCH = 23.4575 / 33
SINGLE = list(PER_EPOCH)
# slots: 0=GPU0 32GB; 1=GPU1 32GB; 2=GPU2 26.3GiB; 3=new private 4080S 32GB
MEMORY_OK = {  # which slots can run each single job
    "baseline": {0, 1, 2, 3},
    "d1_sch1": {0, 1, 3},      # ~27.3GB > 26.3GiB free on GPU2
    "d1_sch2": {0, 1, 2, 3},
    "tiny": {0, 1, 2, 3},
    "qrefiner": {0, 1, 2, 3},
}


def makespan(E):
    dur = {k: v * E for k, v in PER_EPOCH.items()}
    R = REDHF_PER_EPOCH * E
    best = None
    for red_pair in itertools.combinations(range(4), 2):
        red_set = set(red_pair)
        for assign in itertools.product(range(4), repeat=len(SINGLE)):
            if any(g not in MEMORY_OK[job] for job, g in zip(SINGLE, assign)):
                continue
            # jobs on the red pair: choose before/after; jobs on other GPUs sequential from 0
            pair_jobs = [(job, g) for job, g in zip(SINGLE, assign) if g in red_set]
            for mask in range(1 << len(pair_jobs)):
                pre = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
                after = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
                for bit_i, (job, g) in enumerate(pair_jobs):
                    if (mask >> bit_i) & 1:
                        pre[g] += dur[job]
                    else:
                        after[g] += dur[job]
                for job, g in zip(SINGLE, assign):
                    if g not in red_set:
                        after[g] += dur[job]  # non-red GPUs run jobs from 0 sequentially
                s = max(pre[red_pair[0]], pre[red_pair[1]])
                rf = s + R
                t_pair = max(rf + after[red_pair[0]], rf + after[red_pair[1]])
                t_others = max(after[g] for g in range(4) if g not in red_set)
                T = max(t_pair, t_others, s)
                if best is None or T < best[0]:
                    best = (T, red_pair, assign, mask, s, rf, t_pair, t_others)
    return best, R


if __name__ == "__main__":
    for E in [100, 95, 92, 90, 88, 85, 82, 80, 78, 75, 72, 70, 68, 65, 62, 60, 58, 55, 52, 50]:
        best, R = makespan(E)
        T, red_pair, assign, mask, s, rf, t_pair, t_others = best
        print(f"E={E:3d}: min makespan={T:6.1f}h ({T/24:4.2f}d) | red_pair={red_pair} R={R:.1f} start={s:.1f} end={rf:.1f} | assign={dict(zip(SINGLE, assign))}")
