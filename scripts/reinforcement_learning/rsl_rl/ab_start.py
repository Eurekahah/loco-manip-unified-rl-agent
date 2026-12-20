"""Strict weight-only initialization for hybrid reward ablations."""
import copy
import torch


@torch.no_grad()
def warm_start(policy, path, obs, expanded):
    dims = {k: v.shape[-1] for k, v in obs.items()}
    print("AB layout", dims, "action", policy.actor[-1].out_features, flush=True)
    assert [dims[k] for k in ("policy", "history", "privileged", "critic")] == [83, 700, 54, 86]
    assert policy.actor[-1].out_features == 16 and dims.get("critic_extra", 0) == (196 if expanded else 0)
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    key = "critic.0.weight"
    weight = state[key]
    assert weight.shape == (512, 140)
    reference = copy.deepcopy(policy)
    reference.critic[0] = torch.nn.Linear(140, 512).to(weight.device)
    reference.load_state_dict(state)
    reference.to(obs["policy"].device)
    if expanded:
        state[key] = torch.nn.functional.pad(weight, (0, dims["critic_extra"]))
    policy.load_state_dict(state)
    reference.eval()
    policy.eval()
    assert torch.equal(reference.act_inference(obs), policy.act_inference(obs))
    x = policy.get_critic_obs(obs).double().cpu()
    old = reference.critic.cpu().double()(x[:, :140])
    new = copy.deepcopy(policy.critic).cpu().double()(x)
    torch.testing.assert_close(old, new, atol=1e-10, rtol=1e-10)
    policy.train()
    print("AB migration passed", x.shape, flush=True)


@torch.no_grad()
def matched_scratch(policy, env, seed):
    """Draw the same random shared weights in both arms, independent of critic width."""
    import hashlib

    terrain = env.unwrapped.scene.terrain
    obs = env.get_observations()
    dims = {k: v.shape[-1] for k, v in obs.items()}
    assert [dims[k] for k in ("policy", "history", "privileged", "critic")] == [83, 700, 54, 86]
    assert policy.actor[-1].out_features == 16
    assert terrain.terrain_levels.max().item() == 0
    extra_dims = dims.get("critic_extra", 0) + dims.get("critic_scan", 0)
    if "critic_scan" in obs:
        assert dims["critic_scan"] == 187 and torch.isfinite(obs["critic_scan"]).all()
    assert policy.critic[0].in_features == 140 + extra_dims
    torch.manual_seed(seed + 1)
    reference = copy.deepcopy(policy.critic).cpu()
    reference[0] = torch.nn.Linear(140, 512)
    for layer in reference:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    state = reference.state_dict()
    state["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, extra_dims))
    policy.critic.load_state_dict(state)
    digest = hashlib.sha256()
    for key, value in sorted(policy.state_dict().items()):
        if key == "critic.0.weight":
            value = value[:, :140]
        digest.update(value.cpu().contiguous().numpy().tobytes())
    print("SCRATCH", digest.hexdigest(), dims, "level=0", terrain.terrain_types.bincount().tolist(), flush=True)
