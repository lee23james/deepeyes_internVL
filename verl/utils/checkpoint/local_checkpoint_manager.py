# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import torch

from verl.utils.fs import copy_to_local

from .checkpoint_manager import BaseCheckpointManager


class LocalCheckpointManager(BaseCheckpointManager):
    """
    Minimal checkpoint manager for single-process debug training without FSDP.
    """

    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load: bool = False):
        if local_path is None:
            return

        local_model_path = copy_to_local(os.path.join(local_path, "model.pt"))
        local_optim_path = copy_to_local(os.path.join(local_path, "optim.pt"))
        local_extra_state_path = copy_to_local(os.path.join(local_path, "extra_state.pt"))

        model_state_dict = torch.load(local_model_path, map_location="cpu", weights_only=False)
        optimizer_state_dict = torch.load(local_optim_path, map_location="cpu", weights_only=False)
        extra_state_dict = torch.load(local_extra_state_path, map_location="cpu", weights_only=False)

        self.model.load_state_dict(model_state_dict)
        if self.optimizer is not None and optimizer_state_dict is not None:
            self.optimizer.load_state_dict(optimizer_state_dict)

        if self.lr_scheduler is not None and extra_state_dict.get("lr_scheduler") is not None:
            self.lr_scheduler.load_state_dict(extra_state_dict["lr_scheduler"])
        if "rng" in extra_state_dict:
            self.load_rng_state(extra_state_dict["rng"])

    def save_checkpoint(self, local_path: str, hdfs_path: str = None, global_step: int = 0, max_ckpt_to_keep=None):
        if local_path is None:
            return

        self.previous_global_step = global_step
        if (
            max_ckpt_to_keep
            and isinstance(max_ckpt_to_keep, int)
            and max_ckpt_to_keep > 0
            and len(self.previous_saved_paths) >= max_ckpt_to_keep
        ):
            keep_start = len(self.previous_saved_paths) - max_ckpt_to_keep + 1
            self.remove_previous_save_local_path(self.previous_saved_paths[:keep_start])
            self.previous_saved_paths = self.previous_saved_paths[keep_start:]

        local_path = self.local_mkdir(local_path)
        torch.distributed.barrier()

        model_path = os.path.join(local_path, "model.pt")
        optim_path = os.path.join(local_path, "optim.pt")
        extra_path = os.path.join(local_path, "extra_state.pt")

        torch.save(self.model.state_dict(), model_path)
        torch.save(self.optimizer.state_dict() if self.optimizer is not None else None, optim_path)
        torch.save(
            {
                "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                "rng": self.get_rng_state(),
            },
            extra_path,
        )

        if "hf_model" in self.checkpoint_contents and self.rank == 0:
            hf_local_path = os.path.join(local_path, "huggingface")
            os.makedirs(hf_local_path, exist_ok=True)
            self.model.config.save_pretrained(hf_local_path)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(hf_local_path)

        torch.distributed.barrier()
        self.previous_saved_paths.append(local_path)
