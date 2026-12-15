from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.connectors.common.numpy_to_tensor import NumpyToTensor
from ray.rllib.connectors.learner.general_advantage_estimation import GeneralAdvantageEstimation
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.postprocessing.value_predictions import compute_value_targets
from ray.rllib.utils.postprocessing.zero_padding import (
    split_and_zero_pad_n_episodes,
    unpad_data_if_necessary,
)


def compute_value_targets_smdp(
    values: np.ndarray,
    rewards: np.ndarray,
    terminateds: np.ndarray,
    truncateds: np.ndarray,
    gammas: np.ndarray,
    lambda_: float,
) -> np.ndarray:
    orig_values = flat_values = values * (1.0 - terminateds)

    flat_values = np.append(flat_values, 0.0)
    intermediates = rewards + gammas * (1.0 - lambda_) * flat_values[1:]
    continues = 1.0 - terminateds

    Rs = []
    last = flat_values[-1]
    for t in reversed(range(intermediates.shape[0])):
        last = intermediates[t] + continues[t] * gammas[t] * lambda_ * last
        Rs.append(last)
        if truncateds[t]:
            last = orig_values[t]

    value_targets = np.stack(list(reversed(Rs)), axis=0)
    return value_targets.astype(np.float32)


def _slice_batch_tree(data: Any, start: int, end: int) -> Any:
    if isinstance(data, dict):
        return {k: _slice_batch_tree(v, start, end) for k, v in data.items()}
    if isinstance(data, tuple):
        return tuple(_slice_batch_tree(v, start, end) for v in data)
    if isinstance(data, list):
        return [_slice_batch_tree(v, start, end) for v in data]
    if hasattr(data, "shape") and hasattr(data, "__getitem__"):
        if len(data.shape) > 0 and data.shape[0] >= end:
            return data[start:end]
    return data


def _infer_batch_len(data: Any) -> int:
    if isinstance(data, dict):
        for v in data.values():
            n = _infer_batch_len(v)
            if n > 0:
                return n
        return 0
    if isinstance(data, (list, tuple)):
        for v in data:
            n = _infer_batch_len(v)
            if n > 0:
                return n
        return 0
    if hasattr(data, "shape") and len(data.shape) > 0:
        return int(data.shape[0])
    return 0


class ChunkedGeneralAdvantageEstimation(GeneralAdvantageEstimation):
    _figar_log_counter = 0  # class-level counter for periodic logging

    def __init__(self, *args, value_chunk_size: int = 512, figar_enabled: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.value_chunk_size = max(1, int(value_chunk_size))
        self.figar_enabled = figar_enabled

    def _compute_values_chunked(self, module: Any, module_batch: dict[str, Any]):
        n = _infer_batch_len(module_batch.get(Columns.OBS))
        if n <= 0:
            n = _infer_batch_len(module_batch)
        if n <= 0:
            raise ValueError("Could not infer batch size for chunked GAE value pass")
        if n <= self.value_chunk_size:
            preds = module.compute_values(module_batch)
            return preds, preds.device

        preds_chunks = []
        device = None
        for start in range(0, n, self.value_chunk_size):
            end = min(start + self.value_chunk_size, n)
            batch_chunk = _slice_batch_tree(module_batch, start, end)
            preds = module.compute_values(batch_chunk)
            if device is None:
                device = preds.device
            preds_chunks.append(convert_to_numpy(preds))

        return np.concatenate(preds_chunks, axis=0), device

    @staticmethod
    def _extract_figar_gammas(sa_episodes_list, module_id, episode_lens, gamma_base, figar_enabled):
        """Build per-step effective gammas from FIGAR episode infos.

        Returns ``None`` when FIGAR is not active (standard fixed-gamma GAE).
        Otherwise returns a flat ``(sum(episode_lens),)`` float64 array of
        effective per-transition gammas.

        Raises ``RuntimeError`` when ``figar_enabled=True`` but the episode
        infos do not contain the expected FIGAR keys — this indicates a
        misconfiguration and must not silently fall back to a wrong discount.
        """
        if not figar_enabled:
            return None

        gammas = []
        for ep in sa_episodes_list:
            if ep.module_id not in (None, module_id):
                continue
            ep_len = len(ep)
            if ep_len == 0:
                continue
            # Slice [1, ..., ep_len] = all step infos (skipping reset info).
            try:
                step_infos = ep.get_infos(slice(1, ep_len + 1))
            except Exception:
                step_infos = [ep.get_infos(t + 1) for t in range(ep_len)]
            for info in step_infos:
                if isinstance(info, dict) and "figar_effective_gamma" in info:
                    gammas.append(float(info["figar_effective_gamma"]))
                else:
                    raise RuntimeError(
                        f"[SMDP-GAE] figar_enabled=True but step info is missing "
                        f"'figar_effective_gamma'. Got: {info!r}. "
                        f"This means the env is not returning FIGAR info for every step."
                    )

        gammas_arr = np.array(gammas, dtype=np.float64)
        return gammas_arr

    def __call__(self, *, rl_module, episodes, batch, **kwargs):
        device = None
        sa_episodes_list = list(self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False))

        vf_preds = {}
        for module_id, module in rl_module._rl_modules.items():
            unwrapped = module.unwrapped()
            if module_id not in batch or not isinstance(unwrapped, ValueFunctionAPI):
                vf_preds[module_id] = None
                continue

            module_vf_preds, module_device = self._compute_values_chunked(unwrapped, batch[module_id])
            device = module_device if module_device is not None else device
            module_vf_preds = convert_to_numpy(module_vf_preds)

            episode_lens = [len(e) for e in sa_episodes_list if e.module_id in [None, module_id]]
            module_vf_preds = unpad_data_if_necessary(episode_lens, module_vf_preds)

            rewards_unpadded = unpad_data_if_necessary(
                episode_lens,
                convert_to_numpy(batch[module_id][Columns.REWARDS]),
            )
            terminateds_unpadded = unpad_data_if_necessary(
                episode_lens,
                convert_to_numpy(batch[module_id][Columns.TERMINATEDS]),
            )
            truncateds_unpadded = unpad_data_if_necessary(
                episode_lens,
                convert_to_numpy(batch[module_id][Columns.TRUNCATEDS]),
            )

            # ── SMDP: per-step discount for FIGAR action repetition ──────
            figar_gammas = self._extract_figar_gammas(
                sa_episodes_list,
                module_id,
                episode_lens,
                self.gamma,
                figar_enabled=self.figar_enabled,
            )

            if figar_gammas is not None:
                module_value_targets = compute_value_targets_smdp(
                    values=module_vf_preds,
                    rewards=rewards_unpadded,
                    terminateds=terminateds_unpadded,
                    truncateds=truncateds_unpadded,
                    gammas=figar_gammas,
                    lambda_=self.lambda_,
                )
            else:
                module_value_targets = compute_value_targets(
                    values=module_vf_preds,
                    rewards=rewards_unpadded,
                    terminateds=terminateds_unpadded,
                    truncateds=truncateds_unpadded,
                    gamma=self.gamma,
                    lambda_=self.lambda_,
                )

            module_advantages = module_value_targets - module_vf_preds
            module_advantages = (module_advantages - module_advantages.mean()) / max(1e-4, module_advantages.std())

            if unwrapped.is_stateful():
                module_advantages = np.stack(
                    split_and_zero_pad_n_episodes(
                        module_advantages,
                        episode_lens=episode_lens,
                        max_seq_len=unwrapped.model_config["max_seq_len"],
                    ),
                    axis=0,
                )
                module_value_targets = np.stack(
                    split_and_zero_pad_n_episodes(
                        module_value_targets,
                        episode_lens=episode_lens,
                        max_seq_len=unwrapped.model_config["max_seq_len"],
                    ),
                    axis=0,
                )

            batch[module_id][Postprocessing.ADVANTAGES] = module_advantages
            batch[module_id][Postprocessing.VALUE_TARGETS] = module_value_targets
            vf_preds[module_id] = module_vf_preds

        if self._numpy_to_tensor_connector is None:
            self._numpy_to_tensor_connector = NumpyToTensor(
                as_learner_connector=True,
                device=device,
            )

        tensor_results = self._numpy_to_tensor_connector(
            rl_module=rl_module,
            batch={
                mid: {
                    Postprocessing.ADVANTAGES: module_batch[Postprocessing.ADVANTAGES],
                    Postprocessing.VALUE_TARGETS: module_batch[Postprocessing.VALUE_TARGETS],
                }
                for mid, module_batch in batch.items()
                if vf_preds.get(mid) is not None
            },
            episodes=episodes,
        )

        for mid, module_batch in tensor_results.items():
            batch[mid].update(module_batch)

        return batch


class FastPPOTorchLearner(PPOTorchLearner):
    """PPO learner with performance optimizations:
    - Fused Adam optimizer (single CUDA kernel per step)
    - TF32 / cudnn.benchmark
    - torch.compile at encoder level (DDP-safe: compiles sub-modules, not the RLModule)
    - Skip per-gradient finite checks
    - Chunked GAE value computation
    - Optional torch.profiler integration
    """

    framework = "torch"

    def configure_optimizers_for_module(self, module_id, config=None):
        """Use fused Adam for single-kernel parameter updates on CUDA."""
        module = self._module[module_id]
        params = self.get_parameters(module)
        use_fused = torch.cuda.is_available() and self.config.learner_config_dict.get("fused_optimizer", True)
        optimizer = torch.optim.Adam(params, fused=use_fused)
        self.register_optimizer(
            module_id=module_id,
            optimizer=optimizer,
            params=params,
            lr_or_lr_schedule=config.lr if config else self.config.lr,
        )

    def build(self) -> None:
        super().build()

        cfg = self.config.learner_config_dict
        self._skip_grad_finite_checks: bool = bool(cfg.get("skip_grad_finite_checks", False))

        # ── AMP (Automatic Mixed Precision) ─────────────────────────────────
        # bf16: same exponent range as fp32, safe for training on Ampere/Ada.
        # fp16: narrower range, needs GradScaler — not recommended for PPO.
        _amp_str = cfg.get("amp_dtype", None)
        if _amp_str == "bf16":
            self._amp_dtype: torch.dtype | None = torch.bfloat16
            print("[FastPPOTorchLearner] AMP enabled: bf16", flush=True)
        else:
            self._amp_dtype = None

        # ── Easy CUDA wins ──────────────────────────────────────────────────
        # TF32 gives free throughput on Ampere GPUs for matmul-heavy models.
        # cudnn.benchmark lets cuDNN auto-tune kernels for fixed input shapes.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if cfg.get("compile_module", False):
            compile_backend = cfg.get("compile_backend", "inductor")
            compile_mode = cfg.get("compile_mode", "default")
            compile_dynamic = cfg.get("compile_dynamic", None)
            compiled_count = 0
            for mod in self.module._rl_modules.values():
                unwrapped = mod.unwrapped() if hasattr(mod, "unwrapped") else mod
                ac_encoder = getattr(unwrapped, "encoder", None)
                if ac_encoder is None:
                    continue

                compiled = torch.compile(
                    ac_encoder,
                    backend=compile_backend,
                    mode=compile_mode,
                    dynamic=compile_dynamic,
                )
                unwrapped.encoder = compiled
                compiled_count += 1
                print(
                    f"[FastPPOTorchLearner] Compiled ActorCriticEncoder "
                    f"(backend={compile_backend}, mode={compile_mode}, dynamic={compile_dynamic})",
                    flush=True,
                )
            if compiled_count == 0:
                print("[FastPPOTorchLearner] Warning: compile_module=True but no encoders found to compile", flush=True)

        if self._skip_grad_finite_checks:
            print(
                "[FastPPOTorchLearner] Fast optimizer path enabled: skipping per-gradient finite checks.",
                flush=True,
            )

        # ── Replace GAE connector with chunked version ──────────────────────
        if self._learner_connector is None:
            return

        chunk_size = int(cfg.get("gae_value_chunk_size", 512))
        figar_enabled = bool(cfg.get("figar_enabled", False))
        replaced = False
        new_connectors = []
        for connector in self._learner_connector.connectors:
            if isinstance(connector, GeneralAdvantageEstimation):
                new_connectors.append(
                    ChunkedGeneralAdvantageEstimation(
                        gamma=self.config.gamma,
                        lambda_=self.config.lambda_,
                        value_chunk_size=chunk_size,
                        figar_enabled=figar_enabled,
                    )
                )
                replaced = True
            else:
                new_connectors.append(connector)

        if replaced:
            self._learner_connector.connectors = new_connectors

    def compute_gradients(self, postprocessed_batch, **kwargs):
        if self._amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=self._amp_dtype):
                return super().compute_gradients(postprocessed_batch, **kwargs)
        return super().compute_gradients(postprocessed_batch, **kwargs)

    def apply_gradients(self, gradients_dict: Dict[Any, Any]) -> None:
        if not self._skip_grad_finite_checks:
            super().apply_gradients(gradients_dict)
            return

        for pid, grad in gradients_dict.items():
            self._params[pid].grad = grad

        for module_id, optimizer_names in self._module_optimizers.items():
            for optimizer_name in optimizer_names:
                optim = self.get_optimizer(module_id, optimizer_name)

                if self._lr_scheduler_classes is not None:
                    if module_id not in self._lr_schedulers or optimizer_name not in self._lr_schedulers[module_id]:
                        self._lr_schedulers[module_id] = {optimizer_name: []}
                        if isinstance(self._lr_scheduler_classes, dict):
                            scheduler_classes = self._lr_scheduler_classes[module_id]
                        else:
                            scheduler_classes = self._lr_scheduler_classes
                        for scheduler_class in scheduler_classes:
                            self._lr_schedulers[module_id][optimizer_name].append(scheduler_class(optim))

                if self._grad_scalers is not None:
                    scaler = self._grad_scalers[module_id]
                    scaler.step(optim)
                    self.metrics.log_value(
                        (module_id, "_torch_grad_scaler_current_scale"),
                        scaler.get_scale(),
                        window=1,
                    )
                    scaler.update()
                else:
                    optim.step()
