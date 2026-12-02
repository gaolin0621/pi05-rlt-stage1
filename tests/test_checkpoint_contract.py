import json
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from piper_rlt.backend import checkpoint_contract
from piper_rlt.contracts import NAMES, ROLES

class CheckpointContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        cfg = dict(type='pi05', use_relative_actions=True, action_feature_names=NAMES,
                   output_features={'action': {'shape': [14]}}, chunk_size=50,
                   input_features={'observation.images.'+r: {'shape': [3,480,640]} for r in ROLES})
        (self.root/'config.json').write_text(json.dumps(cfg))
        (self.root/'model.safetensors').write_bytes(b'identity-only fixture')
        (self.root/'policy_postprocessor.json').write_text('{"steps": []}')
        save_file({f'{k}.{q}':torch.full((14,),v) for k in ('action','observation.state')
                   for q,v in (('q01',-1.),('q99',1.))}, str(self.root/'norm.safetensors'))

    def processor(self, exclude, enabled=True, names=None):
        steps = [dict(registry_name='delta_actions_processor',config=dict(
            enabled=enabled,exclude_joints=exclude,action_names=NAMES if names is None else names)),
            dict(registry_name='normalizer_processor',config={'norm_map':{'ACTION':'QUANTILES','STATE':'QUANTILES'}},state_file='norm.safetensors')]
        (self.root/'policy_preprocessor.json').write_text(json.dumps({'steps':steps}))

    def test_both_absolute_gripper_conventions(self):
        for exclusions in (['gripper'], ['left_gripper_width_m','right_gripper_width_m']):
            self.processor(exclusions)
            codec, identity = checkpoint_contract(self.root)
            self.assertEqual(len(identity),64)
            self.assertEqual(codec.a0.shape,(14,))

    def test_wrong_relative_semantics_rejected(self):
        for exclusions,enabled,names in (([],True,NAMES),(['right_gripper_width_m'],True,NAMES),
                                        (['gripper'],False,NAMES),(['gripper'],True,NAMES[::-1])):
            self.processor(exclusions,enabled,names)
            with self.assertRaisesRegex(ValueError,'relative-action'):
                checkpoint_contract(self.root)

if __name__ == '__main__': unittest.main()
