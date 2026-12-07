# Adapted for the bundled RAPID runtime. See the README for upstream attribution.
# Copyright (c) 2023, Zikang Zhou. All rights reserved.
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
from typing import Optional

import torch
from torchmetrics import Metric

from rapid._runtime.metrics.utils import valid_filter


class minJADE(Metric):

    def __init__(self,
                 max_guesses: int = 6,
                 **kwargs) -> None:
        super(minJADE, self).__init__(**kwargs)
        self.add_state('sum', default=torch.tensor(0.0), dist_reduce_fx='sum')
        self.add_state('count', default=torch.tensor(0), dist_reduce_fx='sum')
        self.max_guesses = max_guesses

    def update(self,
               batch_agent_idx: torch.Tensor,
               pred: torch.Tensor,
               target: torch.Tensor,
               prob: Optional[torch.Tensor] = None,
               valid_mask: Optional[torch.Tensor] = None,
               keep_invalid_final_step: bool = True,
               min_criterion: str = 'FDE') -> None:
        pred, target, prob, valid_mask, _ = valid_filter(pred, target, prob, valid_mask, None, keep_invalid_final_step)
        # pred_topk, _ = topk(self.max_guesses, pred, prob)
        pred_topk = pred
        # pred_topk [num_agents, num_modes, 60, 2]
        # valid_mask [num_agents, 60]
        # ade [num_agents, num_modes]
        ade = ((torch.norm(pred_topk - target.unsqueeze(1), p=2, dim=-1) *
                valid_mask.unsqueeze(1)).sum(dim=-1) / valid_mask.sum(dim=-1).unsqueeze(1))


        temp_ade = {}
        for i in range(pred.size(0)):
            sc_id = batch_agent_idx[i].item()
            if sc_id not in temp_ade:
                temp_ade[sc_id] = [ade[i]]
            else:
                temp_ade[sc_id].append(ade[i])


        for key in temp_ade.keys():
            temp_ade[key] = torch.stack(temp_ade[key]).mean(dim=0).min()

        for key in temp_ade.keys():
            self.sum += temp_ade[key]

        self.count += len(temp_ade)

        # print(self.sum / self.count, self.count)

    def compute(self) -> torch.Tensor:
        return self.sum / self.count
