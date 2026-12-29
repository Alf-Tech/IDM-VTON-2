"""CPU-only regression for the real training loop's update bookkeeping.

The tensor forward pass and pipeline export require the CUDA model stack and
weights. Exercise the original loop control flow with those operations replaced
by small test doubles; retain gradient accumulation, optimizer calls, progress,
logging, and the termination conditions from train_xl.py.
"""
import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
import unittest


class FakeAccelerator:
    def __init__(self, accumulation_steps, batches):
        self.accumulation_steps = accumulation_steps
        self.batches = batches
        self.microsteps = 0
        self.sync_gradients = False
        self.context_models = []
        self.logged_steps = []

    @contextlib.contextmanager
    def accumulate(self, *models):
        self.context_models.append(models)
        self.microsteps += 1
        self.sync_gradients = (
            self.microsteps % self.accumulation_steps == 0
            or self.microsteps % self.batches == 0
        )
        if self.microsteps % self.batches == 0:
            self.microsteps = 0
        yield

    def backward(self, loss):
        pass

    def clip_grad_norm_(self, params, limit):
        pass

    def log(self, payload, step):
        self.logged_steps.append(step)


class FakeOptimizer:
    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.updates = 0
        self.batches = 0

    def step(self):
        self.batches += 1
        if self.accelerator.sync_gradients:
            self.updates += 1

    def zero_grad(self):
        pass


class FakeProgress:
    def __init__(self):
        self.count = 0

    def update(self, n):
        self.count += n

    def set_postfix(self, **kwargs):
        pass


def training_loop():
    tree = ast.parse((Path(__file__).resolve().parents[1] / 'train_xl.py').read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    epoch = next(node for node in main.body if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'epoch')
    batch = next(node for node in epoch.body if isinstance(node, ast.For))
    accumulation = next(node for node in batch.body if isinstance(node, ast.With))
    # Keep the actual with-items and tail from backward onward, dropping model computation.
    start = next(i for i, node in enumerate(accumulation.body) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'backward')
    # Exercise the actual validation guard, replacing GPU inference with a counter.
    validation = accumulation.body[0]
    validation.body = ast.parse("validation_steps.append(global_step)").body
    accumulation.body = [validation, *accumulation.body[start:]]
    # Disable pipeline export, but retain outer-loop stopping logic.
    epoch.body = [node for node in epoch.body if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.BinOp) and isinstance(node.test.left.op, ast.Mod))]
    return compile(ast.fix_missing_locations(ast.Module(body=[epoch], type_ignores=[])), 'train_xl.py', 'exec')


class StepAccountingTests(unittest.TestCase):
    def run_loop(self, accumulation_steps, batches, max_steps):
        accelerator = FakeAccelerator(accumulation_steps, batches)
        optimizer = FakeOptimizer(accelerator)
        progress = FakeProgress()
        loss = SimpleNamespace(detach=lambda: SimpleNamespace(item=lambda: 0.0))
        scope = dict(
            accelerator=accelerator, optimizer=optimizer, progress_bar=progress,
            args=SimpleNamespace(
                num_train_epochs=10, max_train_steps=max_steps,
                gradient_accumulation_steps=accumulation_steps, logging_steps=2,
            ),
            unet='unet', image_proj_model='projection', params_to_opt=[],
            train_dataloader=range(batches), first_epoch=0, global_step=0,
            train_loss=0.0, loss=loss, validation_steps=[],
        )
        exec(training_loop(), scope)
        self.assertEqual(scope['global_step'], max_steps)
        self.assertEqual(progress.count, max_steps)
        self.assertEqual(optimizer.updates, max_steps)
        self.assertEqual(accelerator.logged_steps, list(range(1, max_steps + 1)))
        self.assertEqual(scope['validation_steps'], list(range(0, max_steps, 2)))
        self.assertEqual(accelerator.context_models, [('unet', 'projection')] * optimizer.batches)
        return optimizer.batches

    def test_default_counts_each_optimizer_update_once(self):
        self.assertEqual(self.run_loop(1, 10, 4), 4)

    def test_accumulation_counts_only_synced_updates(self):
        self.assertEqual(self.run_loop(2, 10, 4), 8)

    def test_partial_final_accumulation_and_next_epoch(self):
        self.assertEqual(self.run_loop(3, 5, 3), 8)


if __name__ == '__main__':
    unittest.main()
