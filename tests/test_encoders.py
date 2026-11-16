"""Spec §8 tests 4 (freezing) and 5 (strict checkpoint load)."""
from __future__ import annotations

import torch

from dove_cxr.models.roi_encoder import load_rgrg_detector


def test_4_frozen_modules_have_no_trainable_parameters(full_unit):
    frozen = {"msv.xrv_model": full_unit.msv.xrv_model, "roi.detector": full_unit.roi.detector}
    for name, module in frozen.items():
        params = list(module.parameters())
        assert params, name
        assert not any(p.requires_grad for p in params), f"{name} has trainable parameters"

    trainable = full_unit.trainable_parameter_counts()
    frozen_counts = full_unit.frozen_parameter_counts()
    assert set(trainable) == {"msv.proj", "mlp", "fc_r", "ifa"}
    assert sum(trainable.values()) == sum(p.numel() for p in full_unit.parameters() if p.requires_grad)
    print("\n[test 4] trainable parameters per module:")
    for k, v in trainable.items():
        print(f"    {k:<14} {v:>12,}")
    print(f"    {'TOTAL':<14} {sum(trainable.values()):>12,}")
    print("[test 4] frozen parameters per module:")
    for k, v in frozen_counts.items():
        print(f"    {k:<14} {v:>12,}")


def test_4_frozen_modules_stay_in_eval_mode_after_train(full_unit):
    full_unit.train()
    assert full_unit.training and full_unit.mlp.training and full_unit.ifa.training
    for module in (full_unit.msv.xrv_model, full_unit.roi.detector):
        assert module.training is False
        assert not any(m.training for m in module.modules()), "a frozen submodule is in train mode"
    full_unit.eval()
    full_unit.train()                       # a second round trip must not un-freeze anything
    assert full_unit.msv.xrv_model.training is False and full_unit.roi.detector.training is False


def test_4_batchnorm_statistics_do_not_move_in_train_mode(full_unit, device):
    full_unit.train()
    bns = [m for mod in (full_unit.msv.xrv_model, full_unit.roi.detector) for m in mod.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert len(bns) == 106                  # 53 in each ResNet-50
    before = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]
    torch.manual_seed(0)
    full_unit(x_msv=torch.empty(2, 1, 512, 512, device=device).uniform_(-1024, 1024), x_roi=torch.randn(2, 1, 512, 512, device=device))
    for m, (mean, var, n) in zip(bns, before):
        assert torch.equal(m.running_mean, mean) and torch.equal(m.running_var, var) and torch.equal(m.num_batches_tracked, n)


def test_5_rgrg_checkpoint_loads_strictly(paths):
    detector = load_rgrg_detector(paths.rgrg_root, paths.rgrg_ckpt)     # strict=True inside: raises on any mismatch
    assert list(detector.load_result.missing_keys) == []
    assert list(detector.load_result.unexpected_keys) == []
    ckpt = torch.load(paths.rgrg_ckpt, map_location="cpu", weights_only=True, mmap=True)["model"]
    ckpt_keys = {k[len("object_detector."):] for k in ckpt if k.startswith("object_detector.")}
    assert ckpt_keys == set(detector.state_dict()), "key names differ (a rename was needed)"
    w = "roi_heads.dim_reduction.weight"
    assert torch.equal(detector.state_dict()[w], ckpt["object_detector." + w])      # weights really came from the file
    assert detector.roi_heads.dim_reduction.out_features == 1024                     # D_roi
    assert not detector.training and not any(p.requires_grad for p in detector.parameters())
    print(f"\n[test 5] strict load OK: {len(ckpt_keys)} keys, 0 missing, 0 unexpected")
