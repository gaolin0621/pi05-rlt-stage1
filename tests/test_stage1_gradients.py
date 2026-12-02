import unittest
from types import SimpleNamespace
import torch
from piper_rlt.upstream import RLTokenEncoder, RLTokenDecoder

class Stage1GradientTest(unittest.TestCase):
    def test_all_token_parameters_receive_finite_gradients(self):
        torch.manual_seed(42)
        cfg=SimpleNamespace(rlt_hidden_dim=16,vlm_hidden_dim=16,rlt_num_heads=2,
                            rlt_dropout=.1,rlt_encoder_layers=2,rlt_decoder_layers=2)
        encoder,decoder=RLTokenEncoder(cfg),RLTokenDecoder(cfg)
        target=torch.randn(2,8,16);mask=torch.ones(2,8,dtype=torch.bool)
        mask[1,-2:]=False
        z=encoder(target,mask)
        prediction=decoder(z,target,mask)
        loss=((prediction-target).square().mean(-1)*mask).sum()/mask.sum()
        loss.backward()
        for name,p in list(encoder.named_parameters())+list(decoder.named_parameters()):
            self.assertTrue(p.requires_grad,name)
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        self.assertEqual(z.shape,(2,16))
