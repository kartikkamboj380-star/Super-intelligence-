"""Optional real llama.cpp interoperability test; see docs/GGUF.md."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('GGUF_TEST_QUANTIZER') and importlib.util.find_spec('gguf') and importlib.util.find_spec('numpy'), 'requires GGUF_TEST_QUANTIZER and gguf/numpy')
class RealLlamaCppTest(unittest.TestCase):
    def test_real_quantization_and_independent_reader(self):
        import gguf
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'input.gguf', Path(tmp) / 'quant.gguf'
            w = gguf.GGUFWriter(src, 'llama')
            w.add_name('Synthetic tiny model'); w.add_context_length(64)
            w.add_embedding_length(32); w.add_block_count(1); w.add_feed_forward_length(64)
            w.add_head_count(4); w.add_head_count_kv(4); w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(8)
            w.add_tokenizer_model('llama'); w.add_token_list(['<unk>', '<s>', '</s>'] + ['t' + str(i) for i in range(29)])
            w.add_token_scores([0.0] * 32); w.add_token_types([1] * 32); w.add_bos_token_id(1); w.add_eos_token_id(2)
            rng = np.random.default_rng(5)
            shapes = [('token_embd.weight', (32, 32)), ('output.weight', (32, 32)), ('output_norm.weight', (32,)),
                      ('blk.0.attn_norm.weight', (32,)), ('blk.0.ffn_norm.weight', (32,)),
                      ('blk.0.attn_q.weight', (32, 32)), ('blk.0.attn_k.weight', (32, 32)),
                      ('blk.0.attn_v.weight', (32, 32)), ('blk.0.attn_output.weight', (32, 32)),
                      ('blk.0.ffn_gate.weight', (64, 32)), ('blk.0.ffn_up.weight', (64, 32)), ('blk.0.ffn_down.weight', (32, 64))]
            for name, shape in shapes:
                w.add_tensor(name, rng.standard_normal(shape).astype(np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            result = subprocess.run([sys.executable, '-m', 'gguf_tools', 'quantize', str(src), str(dst), '--tool', os.environ['GGUF_TEST_QUANTIZER'], '--type', 'Q4_0', '--threads', '1'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            original, output = gguf.GGUFReader(src), gguf.GGUFReader(dst)
            self.assertEqual(len(original.tensors), len(output.tensors))
            self.assertTrue(any(str(t.tensor_type) == '2' for t in output.tensors))


if __name__ == '__main__':
    unittest.main()
