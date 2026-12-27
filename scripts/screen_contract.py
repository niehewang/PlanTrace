"""Check the archive interface before acquiring any cross-source answers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import composite as c
import rank_screen as s


def verify_identities(root):
    expected = (24, 99, 100, 12, 10, 39, 40, 7, 16)
    layout = (s.NREF, s.NCAL, s.NNEG, s.NSOURCE, s.NDONOR,
              s.RF_CAL, s.RF_TEST, s.N_METHOD, s.B)
    c.require(layout == expected and len(s.TASKS) == 8, "screen layout")
    count = 0
    for z, key in enumerate(s.TASKS):
        for j in range(s.NSOURCE):
            path = root/"composite"/key/f"owner_{j:02d}.npz"
            with np.load(path, allow_pickle=False) as f:
                c.require(np.array_equal(f["method"], s.ORDER)
                          and np.array_equal(f["rf_seed"], c.seeds(z))
                          and np.array_equal(f["rf_kind"], ["rf_cal"]*39+["rf_test"]*40),
                          "inconsistent forest identities")
            count += 1
    c.require(count == 96, "missing forest panels")
    return count


def integration_test():
    """Synthetic archive round trip, 96 identity checks and one 12-source rank panel."""
    from one_bit import Panel, Service, query, evaluate_all
    rng = np.random.default_rng(8712)
    draw = lambda n: np.exp(.11*rng.standard_normal((n, 35)))
    ids = np.tile(np.arange(35)[:, None], (1, 3))
    refs, ordinary, forest, half = draw(24), draw(231), draw(79), draw(120)
    names = np.array(s.roles()[24:]+s.families())
    expected = np.array([c.role(i) for i in range(79)])
    c.require(expected.tolist() == ["rf_cal"]*39+["rf_test"]*40, "forest role writer")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for z, key in enumerate(s.TASKS):
            target = root/"composite"/key
            target.mkdir(parents=True)
            for j in range(12):
                last = target/f"owner_{j:02d}.npz"
                np.savez(last, method=np.array(s.ORDER), rf_kind=expected, rf_seed=c.seeds(z))
        c.require(verify_identities(root) == 96, "input identity scan")
        invalid = np.array(["rf_cal"]*39+["rf"]*40)
        np.savez(last, method=np.array(s.ORDER), rf_kind=invalid, rf_seed=c.seeds(z))
        try:
            verify_identities(root)
        except ValueError as exc:
            c.require("forest identities" in str(exc), "unexpected precheck failure")
        else:
            raise AssertionError("invalid last archive accepted")
        np.savez(last, method=np.array(s.ORDER), rf_kind=expected, rf_seed=c.seeds(z))
        key = s.TASKS[0]
        score = []
        for j in range(12):
            # Build the clean 16-query historical fields with the standard service API.
            gap = np.vstack((ordinary, draw(34)))
            gap[names == "share50"] = half[s.TARGET == j]
            d = Panel(gap[231], refs, ids, 200000+j)
            d.reference = refs
            old = root/f"clean_{j}.npz"
            svc = Service(gap, rng.uniform(-.5, .5, 265), 16, "clean", 208000+j, .05)
            primary, _, _ = query(d, svc, 16)
            policies = {"Proposed": primary, **evaluate_all(d, svc, 16)}
            data = {"kind": names, "clean16_logscale": svc.a}
            for method, values in policies.items():
                for label, a in zip(("score", "case", "toll", "bit"), values):
                    data["clean16_"+method+"_"+label] = a
            c.archive(old, **data)
            tree = s.historical(old)
            original = c.original_scores(old, tree["score"][:, 199:], tree["score"][:, 99:199])
            new = c.acquire(d, forest, 0, j)
            table = c.compare(*original, new["score"])
            c.require(table["evaluated_kind"].tolist() == ["ind"]*100+["rf"]*40+["share50"]*10,
                      "forest reporting labels")
            path = root/"composite"/key/f"owner_{j:02d}.npz"
            path.unlink()  # Replace just the synthetic metadata stub with a full archive.
            c.archive(path, **new, **table, rf_seed=c.seeds(0), rf_kind=expected)
            with np.load(path, allow_pickle=False) as rf:
                if j == 0:
                    # Changed roles, permutations or shifted scores must fail before querying.
                    mixed = expected.copy()
                    mixed[[38, 39]] = mixed[[39, 38]]
                    bad = (("rf_kind", invalid), ("rf_kind", mixed),
                           ("method", rf["method"][::-1]), ("rf_seed", rf["rf_seed"][::-1]),
                           ("original_cal", rf["original_cal"]+1.))
                    with patch.object(s, "query_missing", side_effect=AssertionError) as blocked:
                        for field, value in bad:
                            try:
                                s.joint_trace(d, half, {**tree}, {**rf, field:value}, 0, 0)
                            except ValueError as exc:
                                reason = "source score alignment" if field == "original_cal" else "RF identities"
                                c.require(str(exc) == reason, "wrong rejection")
                            else:
                                raise AssertionError("corrupt panel accepted")
                        blocked.assert_not_called()
                trace = s.joint_trace(d, half, tree, rf, 0, j)
                c.require(np.array_equal(trace["score"][:, 199:278], rf["score"])
                          and np.array_equal(trace["bit"][:, 199:278], rf["bit"]),
                          "forest rows changed")
            score.append(trace["score"])
        verify_identities(root)
        panel = s.assess(np.stack(score, axis=-1))
        target = root/"screen.npz"
        c.archive(target, **panel)
        with np.load(target, allow_pickle=False) as result:
            c.require(result["score"].shape == (7, 398, 12)
                      and result["p_by_source"].shape == (4, 7, 260, 12)
                      and result["kind"][199:278].tolist() == ["rf_cal"]*39+["rf"]*40,
                      "screen output layout")
            rows = s.counts(key, result)
        macro, changes = s.summary(rows)
        c.require((len(rows), len(macro), len(changes)) == (84, 84, 63)
                  and all(row["n"] == 40 for row in rows if row["population"] == "rf"),
                  "screen output counts")
