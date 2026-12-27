"""Offline tests using generated arrays and an isolated toy file inventory."""
from pathlib import Path
import tempfile
import unittest

from public_runtime import (complete_artifact, digest, load, new_artifact,
                            record, verify_bank, verify_inputs)


def inventory_checks():
    with tempfile.TemporaryDirectory(prefix="planning-test-") as temp:
        root = Path(temp).resolve()
        for name in ("config", "data"):
            (root/name).mkdir()
        dummy = root/"data"/"demo.txt"
        dummy.write_bytes(b"abc")
        record(root/"config"/"inputs.json",
               {"format": "planning-inputs-v1", "assets": [
                   {"group": "demo", "path": "demo.txt", "size": 3, "sha256": digest(dummy)}]})
        inputs = verify_inputs(root, ["demo"])
        folder = new_artifact(root, "tiny")
        group = folder/"demo"
        group.mkdir()
        files = {}
        for name in ("instances.npz", "pool.npz"):
            (group/name).write_bytes(b"toy")
            files[name] = digest(group/name)
        record(group/"bank.json", {"summary": {"task": "demo"}, "sha256": files,
                                    "parts": ["pool.npz"]})
        record(folder/"index.json", {"demo": digest(group/"bank.json")})
        complete_artifact(root, "tiny", inputs)
        assert verify_bank(root, "tiny", ["demo"], inputs) == load(folder/"index.json")
        (group/"pool.npz").write_bytes(b"bad")
        try:
            verify_bank(root, "tiny", ["demo"], inputs)
        except ValueError:
            pass
        else:
            raise AssertionError("a modified input was accepted")


def catalog_checks():
    """Exercise both download layouts without contacting either provider."""
    from unittest.mock import patch
    import data_access as data
    with tempfile.TemporaryDirectory(prefix="input-check-") as tmp:
        root = Path(tmp).resolve()
        config = root/"config"
        config.mkdir()
        assets = []
        payloads = {}
        import hashlib
        for group in data.ROADS + data.POWER:
            paths = ([group+"/sample_"+k+".tntp" for k in ("net", "flow")]
                     if group in data.ROADS else ["EPF/"+group+".csv"])
            for name in paths:
                payloads[name] = b"toy "+name.encode("ascii")
                assets.append(dict(group=group, path=name, size=len(payloads[name]),
                                   sha256=hashlib.sha256(payloads[name]).hexdigest()))
        record(config/"inputs.json", {"format": "planning-inputs-v1", "assets": assets})
        with patch.object(data, "retrieve", lambda a: payloads[a["path"]]), patch("builtins.print"):
            assert len(data.prepare(root, energy_only=True, download=True)) == 4
            all_inputs = data.prepare(root, download=True)
        assert len(all_inputs) == 12 and data.prepare(root) == all_inputs
        assert len(load(root/"data"/"manifest.json")) == 8
        assert len(load(root/"data"/"EPF"/"manifest.json")) == 4
        (root/"data"/assets[0]["path"]).write_bytes(b"changed")
        try:
            data.prepare(root)
        except ValueError:
            pass
        else:
            raise AssertionError("changed input accepted")


def boundary_checks():
    """Exercise saved anchor quotes, their corrected score and both wide scores."""
    import numpy as np
    from bridge import measured, width_adjusted
    from model_bank import NREF, POOL, families, roles
    from one_bit import Panel, Service, evidence, pvalue, query

    rng = np.random.default_rng(315289)
    names = np.array(roles()[NREF:]+families())
    source = int(np.flatnonzero(names == "exact")[0])
    ids = np.tile(np.arange(45)[:, None], (1, 3))
    offsets = .12*(-1.)**np.arange(len(ids))
    offsets[0] = 0.
    refs = np.exp(offsets+rng.normal(0., .005, (NREF, len(ids))))
    d = Panel(np.ones(len(ids)), refs, ids, 7746)
    d.reference = refs
    y = np.exp(rng.normal(0., .12, (len(names), len(ids))))
    assert source == POOL-NREF
    y[source, :] = d.d
    scales = rng.uniform(-.5, .5, len(y))
    scales[source] = 1./128
    svc = Service(y, scales, 16, "clean", 72, .05)
    (original, c, t, b), votes, _ = query(d, svc, 16, "anchor")
    assert svc.n == 16 and votes[source] == 0
    historical = original.copy()
    svc = Service(y, scales, 16, "clean", 72, .05)
    record, rows, _ = measured(d, svc, 16, {"anchor": (c, t, b)}, names, True)
    assert svc.n == 32 and np.array_equal(original, historical)
    right = np.mean(b[:, 6:] == (np.arange(10) % 2 == 1), axis=1)
    corrected = right + .01*np.arctan(evidence(d, c, t, b))/np.pi
    assert right[source] == 1 and np.allclose(record["BoundaryCorrected_score"], corrected)
    assert {r["method"] for r in rows} >= {"BoundaryCorrected", "IPWide", "SACWide"}
    for method in ("BoundaryCorrected", "IPWide", "SACWide"):
        score = record[method+"_score"]
        assert np.array_equal(record[method+"_p"], pvalue(score[names == "cal"], score))
    wide = record["wide_bit"]
    replay = np.exp(scales[:, None])*y[np.arange(len(y))[:, None], record["wide_case"]]
    assert np.array_equal(wide, replay > record["wide_paid"])
    assert np.array_equal(record["wide_toll"], record["wide_paid"])
    expected = np.arange(10) % 2 == 1
    assert np.allclose(record["IPWide_score"], (wide[:, 6:] == expected).mean(1))
    def cosine(bits):
        v = .9*np.eye(2)[bits.astype(int)] + .05
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        return v @ v.swapaxes(-1, -2)
    sac = 1 - np.abs(cosine(wide[:, 6:]) - cosine(expected)).mean(axis=(1, 2))
    assert np.allclose(sac, record["SACWide_score"])
    for budget in (8, 16, 32):
        exact = Service(np.tile(d.d, (201, 1)), np.linspace(-.5, .5, 201),
                        budget, "clean", 72, .05)
        assert np.all(width_adjusted(d, exact, budget)[0] == 1) and exact.n == budget


def run_checks():
    import active_reference
    import anchor_distance
    import bootstrap_auc
    import bridge
    import case_paths
    import composite
    import main_check
    import margin_design
    import nearby
    import neural_bank
    import pair_check
    import passive_all
    import provenance
    import rank_screen
    import routing
    import screen_contract
    import test_certificates
    import transfer
    from threadpoolctl import threadpool_limits
    inventory_checks()
    catalog_checks()
    with threadpool_limits(limits=1):
        for test in (active_reference.self_test, anchor_distance.tests, bootstrap_auc.self_test, routing.self_test,
                     main_check.tests, case_paths.self_test, pair_check.self_test,
                     neural_bank.tests, provenance.self_test, bridge.harness, boundary_checks,
                     transfer.harness, composite.self_test, nearby.self_test,
                     rank_screen.self_test, screen_contract.integration_test,
                     passive_all.self_test, margin_design.tests):
            test()
            print("OK", test.__module__+"."+test.__name__, flush=True)
        suite = unittest.defaultTestLoader.loadTestsFromModule(test_certificates)
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        if not result.testsRun or not result.wasSuccessful():
            raise RuntimeError("certificate checks failed")
    print("Offline synthetic checks passed.")
