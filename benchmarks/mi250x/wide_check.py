"""Wide auto correctness against a dense reference, plus changing atom and pair counts."""
import sys
import torch
from hippynn import settings, custom_kernels as ck
from hippynn.custom_kernels import interaction_sums as sums
from hippynn.custom_kernels.indexed_bilinear import indexmul_pytorch
from hippynn.custom_kernels import indexmul_operations as ops

device = sys.argv[1]
torch.set_num_threads(1)
settings.USE_PREMIX_KERNELS = "auto"
ck.set_custom_kernels("auto" if device == "cuda" else "pytorch")
ck.clear_caches()

def layer(x, q, a, i, j):
    m = ck.mixmsg(x, q, j)
    return ck.angsum(a, m, i, q.shape[0])

def reference(x, q, a, i, j):
    fn = indexmul_pytorch.indexmul
    m = ops.mixmsg(x, q, j, indexmul=fn)
    return ops.angsum(a, m, i, q.shape[0], indexmul=fn)

def check(width, n, degree, fn, double):
    torch.manual_seed(29)
    p = n * degree
    i = torch.arange(n).repeat_interleave(degree).to(device)
    j = (i + torch.arange(1, degree + 1, device=device).repeat(n)) % n
    values = [torch.randint(-1, 2, shape).float() for shape in [(p, 20), (n, 20, width), (p, 9)]]
    def evaluate(op, dev):
        args = [v.to(dev).detach().requires_grad_() for v in values]
        out = op(*args, i.to(dev), j.to(dev))
        grads = torch.autograd.grad(out.sum(), args, create_graph=double)
        more = torch.autograd.grad(sum(g.sum() for g in grads), args) if double else ()
        return [v.detach().cpu() for v in (out, *grads, *more)]
    torch.testing.assert_close(evaluate(fn, device), evaluate(reference, "cpu"), rtol=0, atol=0)
    print("passed", width, n, degree, "double backward" if double else "compiled gradients")

for width in [150, 321, 513]:
    check(width, 11, 3, layer, True)
if device == "cuda":
    assert sums._wide_cache, "No automatic comparison ran"
    print("wide choices", [(k[2:5], fn.__name__) for k, fn in sums._wide_cache.items()])
compiled = torch.compile(layer, dynamic=True, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
check(150, 17, 3, compiled, False)
with torch.compiler.set_stance("fail_on_recompile"):
    check(150, 17, 7, compiled, False)
    check(150, 31, 7, compiled, False)
