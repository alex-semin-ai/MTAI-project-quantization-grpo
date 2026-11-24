"""Patches a checkout of verl-agent for the FAST runner and the quantized sampler. It applies the 20 patches of the classic runner first (patch_verl_agent.py of the folder
grpo, the same file, imported and reused unchanged) and then the patches below. Every patch is an exact text replacement. A text that is not found, or found more often than
expected, stops the run, so another version of verl-agent cannot be patched by mistake. Running it twice is safe. The classic patch script keeps the *.orig copies.
Usage  python patch_verl_agent_fast.py VERL_AGENT_DIR [--check] [--classic-dir DIR]
Every changed place carries the marker  [craftax fast patch]  in a comment. All new behavior is switched by environment variables (see qsampler_hook.py) and is OFF without them,
so a verl-agent patched with this file runs like the classic runner when FASTRL and QSAMPLER are not set.

What the patches do. The timings are the medians of the 14,724 worker calls of the classic 5M run (artifacts/grpo/hs32_g10_lr1e-05, two GPU workers, one call per game step).
  F1  fsdp_vllm.py      FSDPVLLMShardingManager keeps the version of the policy (policy_version) and the mode of the call (sample_mode, train or val).
                        __enter__ returns at once when the vLLM weights are of the current version and vLLM is awake (classic runner, every step. wake up, copy 0.03 s, 0.08 s in total).
                        __exit__ does not sleep any more (classic runner, every step, 0.44 s). release() sleeps once, at the end of a rollout.
  F2  fsdp_vllm.py      update_params passes the weights through qsampler_hook.wrap_params, the place where the sampler noise (fake quantization, Gaussian noise) is applied.
  F3  fsdp_workers.py   update_actor and load_checkpoint count a new policy version. generate_sequences tells the sharding manager if it is a validation call and skips the
                        torch.cuda.empty_cache() after every call. A new worker method rollout_release() (one call for all workers) sleeps vLLM.
  F3b fsdp_workers.py   The three places that give the learner the rollout temperature (old log-probability pass, the update, the reference pass) call
                        qsampler_hook.learner_temperature. With QSAMPLER_LEARNER_T=exact the learner uses temperature 1 while vLLM samples at the rollout temperature (mode temp).
  F4  ray_trainer.py    The trainer calls rollout_release() after a training rollout and after a validation rollout (vLLM sleeps once per phase, the learner gets its memory).
                        After the learner has recomputed old_log_probs it calls qsampler_hook.after_old_log_prob, which logs log rho = log p_learner - log p_sampler (mean, spread,
                        KL estimate, histogram file) and stores the weights of the truncated importance sampling (TIS) when QSAMPLER_TIS=1.
  F5  dp_actor.py       The language model head is applied to the answer positions only (the last response_length + 1 positions) in the learning pass and in the old and reference
                        log-probability passes (86 percent of the weights of the 5M model are in this head, 72 of about 1000 positions are answers). With QSAMPLER_TIS=1 the
                        advantages of a micro-batch are multiplied by the per-token weights min(p_learner / p_sampler, C), which is the TIS loss (the weights are constants).
  F6  rollout_loop.py   One batched tokenizer call per game step (classic runner 0.72 s per step for 240 rows, the driver tokenizes every row twice). The rows go through the same
                        collate_fn, the tests compare every field with the classic code. In a validation rollout all rows are written to an archive (QSAMPLER_ARCHIVE_DIR).
Run test_patch_fast.py to apply the patches to a copy of the pinned verl-agent commit and compile every changed file."""
import importlib.util
import sys
from pathlib import Path

MARK = "[craftax fast patch]"
SP64 = " " * 64
SP52 = " " * 52

PATCHES = {
    "verl/workers/sharding_manager/fsdp_vllm.py": [
        ('logger = logging.getLogger(__file__)\n',
         'logger = logging.getLogger(__file__)\nimport qsampler_hook as _qh  # ' + MARK + '\n', 1),
        ("        self.base_sync_done: bool = 'dummy' not in load_format\n",
         "        self.base_sync_done: bool = 'dummy' not in load_format\n"
         '        self.policy_version = 0  # ' + MARK + ' the weights in vLLM are copied again when this number has changed (update_actor and load_checkpoint count it)\n'
         '        self.sample_mode = "train"  # "val" for a validation call, the worker sets it before every generation\n', 1),
        ('    def __enter__(self):\n        def __collect_lora_params()->OrderedDict:\n',
         '    def __enter__(self):\n'
         '        if _qh.can_skip_sync(self):  # ' + MARK + ' the weights in vLLM are the current ones and vLLM is awake, nothing to copy\n'
         '            if self.device_mesh is not None:\n'
         '                self.torch_random_states = get_torch_device().get_rng_state()\n'
         '                get_torch_device().set_rng_state(self.gen_random_states)\n'
         '            return\n'
         '        def __collect_lora_params()->OrderedDict:\n', 1),
        ('        log_gpu_memory_usage("After del state_dict and empty_cache in sharding manager", logger=logger)\n',
         '        log_gpu_memory_usage("After del state_dict and empty_cache in sharding manager", logger=logger)\n'
         '        _qh.mark_synced(self)  # ' + MARK + '\n', 1),
        ('    def __exit__(self, exc_type, exc_value, traceback):\n        # TODO(ZSL): check this\n',
         '    def __exit__(self, exc_type, exc_value, traceback):\n'
         '        if _qh.keep_awake_exit(self):  # ' + MARK + ' vLLM sleeps once at the end of the rollout (release), not after every game step\n'
         '            self.module.train()\n'
         '            if self.device_mesh is not None:\n'
         '                self.gen_random_states = get_torch_device().get_rng_state()\n'
         '                get_torch_device().set_rng_state(self.torch_random_states)\n'
         '            return\n'
         '        # TODO(ZSL): check this\n', 1),
        ('    @GPUMemoryLogger(role="fsdp vllm sharding_manager", logger=logger)\n    def preprocess_data(self, data: DataProto) -> DataProto:\n',
         '    def release(self):\n'
         '        """' + MARK + ' End of a rollout phase. vLLM sleeps once (weights to the CPU, KV cache freed), as __exit__ did after every game step in the classic runner."""\n'
         '        if not _qh.gate.awake:\n'
         '            return\n'
         '        self.inference_engine.sleep(level=1)\n'
         '        _qh.gate.mark_asleep()\n'
         '        self.module.train()\n'
         '        get_torch_device().empty_cache()\n\n'
         '    @GPUMemoryLogger(role="fsdp vllm sharding_manager", logger=logger)\n    def preprocess_data(self, data: DataProto) -> DataProto:\n', 1),
        ('        loaded_params = model.load_weights(((name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param) for name, param in updated_params.items()))\n',
         '        named = ((name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param) for name, param in updated_params.items())\n'
         '        named = _qh.wrap_params(named, self.policy_version, self.sample_mode)  # ' + MARK + ' the sampler noise (off by default) is applied on the way into vLLM\n'
         '        loaded_params = model.load_weights(named)\n', 1),
    ],
    "verl/workers/fsdp_workers.py": [
        ('        data.meta_info["temperature"] = self.config.rollout.temperature\n        # perform recompute log_prob\n',
         '        data.meta_info["temperature"] = _qh.learner_temperature(self.config.rollout.temperature)  # ' + MARK + ' QSAMPLER_LEARNER_T=exact keeps the learner at temperature 1\n        # perform recompute log_prob\n', 1),
        ('                meta_info={"temperature": self.config.rollout.temperature},\n',
         '                meta_info={"temperature": _qh.learner_temperature(self.config.rollout.temperature)},  # ' + MARK + ' this value also reaches update_policy\n', 1),
        ('        data.meta_info["temperature"] = self.config.rollout.temperature\n        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu\n',
         '        data.meta_info["temperature"] = _qh.learner_temperature(self.config.rollout.temperature)  # ' + MARK + '\n        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu\n', 1),
        ('logger = logging.getLogger(__file__)\n',
         'logger = logging.getLogger(__file__)\nimport qsampler_hook as _qh  # ' + MARK + '\n', 1),
        ('        prompts.meta_info.update(meta_info)\n        with self.rollout_sharding_manager:\n',
         '        prompts.meta_info.update(meta_info)\n'
         '        self.rollout_sharding_manager.sample_mode = "val" if prompts.meta_info.get("validate", False) else "train"  # ' + MARK + '\n'
         '        with self.rollout_sharding_manager:\n', 1),
        ('        output = output.to("cpu")\n\n        # clear kv cache\n        get_torch_device().empty_cache()\n        return output\n',
         '        output = output.to("cpu")\n\n        # clear kv cache\n'
         '        if not _qh.S.skip_empty_cache:  # ' + MARK + ' vLLM has its own allocator, the cache of torch is kept\n'
         '            get_torch_device().empty_cache()\n        return output\n', 1),
        ('    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)\n    def compute_log_prob(self, data: DataProto):\n        # when is_lora is True, we use the actor without lora applied to calculate the log_prob\n',
         '    @register(dispatch_mode=Dispatch.ONE_TO_ALL)\n'
         '    def rollout_release(self):\n'
         '        """' + MARK + ' vLLM sleeps once at the end of a rollout phase."""\n'
         '        sm = getattr(self, "rollout_sharding_manager", None)\n'
         '        if sm is not None and hasattr(sm, "release"):\n'
         '            sm.release()\n'
         '        return True\n\n'
         '    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)\n    def compute_log_prob(self, data: DataProto):\n        # when is_lora is True, we use the actor without lora applied to calculate the log_prob\n', 1),
        ('            offload_fsdp_optimizer(optimizer=self.actor_optimizer)\n            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)\n\n        return output\n',
         '            offload_fsdp_optimizer(optimizer=self.actor_optimizer)\n            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)\n\n'
         '        _qh.note_policy_update(self)  # ' + MARK + ' the weights have changed, vLLM must get the new ones\n        return output\n', 1),
        ('        if self._is_offload_param:\n            load_fsdp_model_to_gpu(self.actor_module_fsdp)\n\n        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)\n',
         '        if self._is_offload_param:\n            load_fsdp_model_to_gpu(self.actor_module_fsdp)\n\n        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)\n'
         '        _qh.note_policy_update(self, local_path)  # ' + MARK + '\n', 1),
    ],
    "verl/trainer/ppo/ray_trainer.py": [
        ('\nimport torch\n', '\nimport torch\nimport qsampler_hook as _qh  # ' + MARK + '\n', 1),
        (SP52 + 'envs=self.val_envs,\n' + SP52 + 'is_train=False,\n' + SP52 + ')\n' + "            print('validation generation end')\n",
         SP52 + 'envs=self.val_envs,\n' + SP52 + 'is_train=False,\n' + SP52 + ')\n'
         '            _qh.release_rollout(self.actor_rollout_wg)  # ' + MARK + ' vLLM sleeps once after the validation rollout\n'
         "            print('validation generation end')\n", 1),
        (SP64 + 'envs=self.envs,\n' + SP64 + 'is_train=True,\n' + SP64 + ')\n',
         SP64 + 'envs=self.envs,\n' + SP64 + 'is_train=True,\n' + SP64 + ')\n'
         '                        _qh.release_rollout(self.actor_rollout_wg)  # ' + MARK + ' vLLM sleeps once after the training rollout, the learner gets the memory\n', 1),
        ('                    if self.use_reference_policy:\n                        # compute reference log_prob\n',
         '                    _qh.after_old_log_prob(batch, metrics, self.global_steps, self.config)  # ' + MARK + ' sampler against learner, TIS weights\n'
         '                    if self.use_reference_policy:\n                        # compute reference log_prob\n', 1),
    ],
    "verl/workers/actor/dp_actor.py": [
        ('logger = logging.getLogger(__file__)\n',
         'logger = logging.getLogger(__file__)\nimport qsampler_hook as _qh  # ' + MARK + '\n', 1),
        ('                output = self.actor_module(\n'
         '                    input_ids=input_ids,\n'
         '                    attention_mask=attention_mask,\n'
         '                    position_ids=position_ids,\n'
         '                    **multi_modal_inputs,\n'
         '                    use_cache=False,\n'
         '                    **extra_args,\n'
         '                )  # prevent model thinks we are generating\n'
         '\n'
         '                if self.use_fused_kernels:\n'
         '                    log_probs = output.log_probs[:, -response_length - 1 : -1]\n',
         '                _qh.install_sliced_head(self.actor_module)  # ' + MARK + ' the output head is applied to the answer positions only (the swap is done once, then a flag)\n'
         '                _qh.set_keep(response_length + 1 if _qh.S.sliced_head else None)  # logits of the answer positions only, the slice below keeps its meaning\n'
         '                try:\n'
         '                    output = self.actor_module(\n'
         '                        input_ids=input_ids,\n'
         '                        attention_mask=attention_mask,\n'
         '                        position_ids=position_ids,\n'
         '                        **multi_modal_inputs,\n'
         '                        use_cache=False,\n'
         '                        **extra_args,\n'
         '                    )  # prevent model thinks we are generating\n'
         '                finally:\n'
         '                    _qh.set_keep(None)\n'
         '\n'
         '                if self.use_fused_kernels:\n'
         '                    log_probs = output.log_probs[:, -response_length - 1 : -1]\n', 1),
        ('        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]\n        if multi_turn:\n            select_keys.append("loss_mask")\n',
         '        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]\n'
         '        if "tis_weights" in data.batch.keys():  # ' + MARK + ' per-token importance weights of the truncated importance sampling\n'
         '            select_keys.append("tis_weights")\n'
         '        if multi_turn:\n            select_keys.append("loss_mask")\n', 1),
        ('                    old_log_prob = data["old_log_probs"]\n                    advantages = data["advantages"]\n',
         '                    old_log_prob = data["old_log_probs"]\n                    advantages = data["advantages"]\n'
         '                    if "tis_weights" in data:  # ' + MARK + ' TIS. The weight is a constant, so the gradient is the weighted policy gradient\n'
         '                        advantages = advantages * data["tis_weights"]\n', 1),
    ],
    "agent_system/multi_turn_rollout/rollout_loop.py": [
        ('import torch\nimport numpy as np\n',
         'import torch\nimport numpy as np\nimport qsampler_hook as _qh  # ' + MARK + '\n', 1),
        ("        batch_size = len(gen_batch.batch['input_ids'])\n        processed_samples = []\n",
         "        fast = _qh.fast_preprocess_batch(self, gen_batch, obs, collate_fn, DataProto, compute_position_id_with_mask)  # " + MARK + " one batched tokenizer call\n"
         "        if fast is not None:\n            return fast\n"
         "        batch_size = len(gen_batch.batch['input_ids'])\n        processed_samples = []\n", 1),
        ('        if is_train:\n            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)\n',
         '        _qh.mark_loop(self, is_train)  # ' + MARK + '\n'
         '        if is_train:\n            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)\n', 1),
        ("            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)\n",
         "            _qh.archive_step(self, batch, active_masks, _step)  # " + MARK + " all rows of a validation step go to the archive\n"
         "            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)\n", 1),
        ('        success: Dict[str, np.ndarray] = envs.success_evaluator(\n',
         '        _qh.archive_close(self)  # ' + MARK + '\n'
         '        success: Dict[str, np.ndarray] = envs.success_evaluator(\n', 1),
    ],
}


def _load_classic(classic_dir):
    candidates = []
    if classic_dir:
        candidates.append(Path(classic_dir) / "patch_verl_agent.py")
    here = Path(__file__).resolve().parent
    candidates += [here / "patch_verl_agent.py", here.parent / "grpo" / "patch_verl_agent.py"]
    for p in candidates:
        if p.is_file():
            spec = importlib.util.spec_from_file_location("patch_verl_agent_classic", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("patch_verl_agent.py of the classic runner not found, give --classic-dir " + ", ".join(str(c) for c in candidates))


def apply_fast(root, check_only=False):
    root = Path(root)
    report = []
    for rel, edits in PATCHES.items():
        path = root / rel
        assert path.is_file(), f"FAILED {path} does not exist, is this a verl-agent checkout?"
        raw = path.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in raw else "\n"
        text = raw.replace("\r\n", "\n")
        changed = False
        for k, (old, new, count) in enumerate(edits):
            n_old, n_new = text.count(old), text.count(new)
            if n_new >= 1:
                report.append((rel, k, "already applied"))
                continue
            assert n_old == count, f"FAILED {rel}, fast patch {k}, the text to replace was found {n_old} times, expected {count}. Another verl-agent version, or the classic patches are missing? {old[:100]!r}"
            if check_only:
                report.append((rel, k, "not applied"))
                continue
            text = text.replace(old, new)
            changed = True
            report.append((rel, k, "applied"))
        if changed:
            backup = path.with_suffix(path.suffix + ".fastorig")
            if not backup.exists():
                backup.write_bytes(raw.encode("utf-8"))
            path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return report


def apply(root, check_only=False, classic_dir=None):
    classic = _load_classic(classic_dir)
    classic_rep = classic.apply(root, check_only=check_only)
    return classic_rep, apply_fast(root, check_only=check_only)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    classic_dir = sys.argv[sys.argv.index("--classic-dir") + 1] if "--classic-dir" in sys.argv else None
    if classic_dir and classic_dir in args:
        args.remove(classic_dir)
    check = "--check" in sys.argv
    classic_rep, fast_rep = apply(args[0], check_only=check, classic_dir=classic_dir)
    for rel, k, state in classic_rep:
        print(f"{state:16s} classic {rel} patch {k}")
    for rel, k, state in fast_rep:
        print(f"{state:16s} fast    {rel} patch {k}")
    print(f"{len(classic_rep)} classic patches, {sum(1 for r in classic_rep if r[2] == 'applied')} applied now | {len(fast_rep)} fast patches, {sum(1 for r in fast_rep if r[2] == 'applied')} applied now")
