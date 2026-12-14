import sys, itertools, numpy as np
import sim
sim_run_kw = {}
orig = sim.NewSM.__init__
def mk(kw):
    def init(self, occ_map, res, ox, oy, x0, **_):
        orig(self, occ_map, res, ox, oy, x0, **kw)
    return init
scn = sys.argv[1]; LAPS = float(sys.argv[3]) if len(sys.argv) > 3 else 1
grid = eval(sys.argv[2])
for kw in grid:
    sim.NewSM.__init__ = mk(kw)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R = sim.run(scn, 1.0, LAPS, 2, verbose=False); P = np.array(R["orig_pf"]).mean(0)
    m = np.array(R['new_sm']).mean(0)
    print('PF mean %.3f p95 %.3f lat %.3f' % (P[0],P[1],P[3]), kw, 'mean %.3f p95 %.3f max %.3f lat %.3f lon %.3f thmax %.1f ms %.1f' % (m[0], m[1], m[2], m[3], m[4], m[5], m[7]), flush=True)
