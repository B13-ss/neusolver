from pathlib import Path
import tempfile

from neusolver.learning.nale import DatasetSpec, NALEDataCollector


def test_nale_data_collector_writes_disjoint_splits_and_passes_audit():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "nale_ds"
        spec = DatasetSpec(
            train_instances=2,
            val_instances=1,
            test_instances=1,
            seeds_per_instance=1,
            min_customers=10,
            max_customers=14,
            iterations=15,
            master_seed=123,
        )
        summary = NALEDataCollector(out, spec).collect(verbose=False)
        assert summary["episodes"] == 4
        assert summary["audit_pass_pct"] == 100.0
        assert summary["edge_examples"] > 0
        assert (out / "episodes.csv").exists()
        assert (out / "telemetry.csv").exists()
        assert (out / "edges.csv").exists()

        # Verify strict instance-ID disjointness across splits
        import csv
        split_ids = {"train": set(), "validation": set(), "test": set()}
        with open(out / "episodes.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                split_ids[row["split"]].add(row["instance_id"])
        assert split_ids["train"].isdisjoint(split_ids["validation"])
        assert split_ids["train"].isdisjoint(split_ids["test"])
        assert split_ids["validation"].isdisjoint(split_ids["test"])
