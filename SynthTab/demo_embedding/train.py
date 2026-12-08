import os
import torch

from amt_tools import tools
from amt_tools.evaluate import validate, append_results, average_results, log_results
from tensorboardX import SummaryWriter
from tqdm import tqdm

__all__ = ['train']

def train(
    model, train_loader, optimizer, epochs,
    checkpoints=0, log_dir='.', scheduler=None, val_set=None,
    estimator=None, evaluator=None, microbatch=None,
):
    writer = SummaryWriter(log_dir)
    start_iter = 0

    model.train()

    for _ in tqdm(range(start_iter, epochs)):
        train_loss = dict()
        
        for batch in tqdm(train_loader, desc='Step'):
            optimizer.zero_grad()
            batch_size = len(batch[tools.KEY_FEATS])
            step_size = microbatch or batch_size
            
            batch_loss = {}
            for start in range(0, batch_size, step_size):
                stop = min(start + step_size, batch_size)
                subset = {key: value[start:stop] for key, value in batch.items()}
                losses = model.run_on_batch(subset)[tools.KEY_LOSS]
                
                weight = (stop - start) / batch_size
                (losses[tools.KEY_LOSS_TOTAL] * weight).backward()
                
                for key, value in tools.dict_to_array(losses).items():
                    batch_loss[key] = batch_loss.get(key, 0.0) + weight * value
            
            train_loss = append_results(train_loss, batch_loss)
            optimizer.step()

            train_loss = average_results(train_loss)
            log_results(train_loss, writer, step=model.iter, tag=f'{tools.TRAIN}/{tools.KEY_LOSS}')

            model.iter += 1
            if model.iter % checkpoints == 0:
                torch.save(model, os.path.join(log_dir, f'{tools.PYT_MODEL}-{model.iter}.{tools.PYT_EXT}'))
                torch.save(optimizer.state_dict(), os.path.join(log_dir, f'{tools.PYT_STATE}-{model.iter}.{tools.PYT_EXT}'))

                if val_set is not None and evaluator is not None:
                    validate(model, val_set, evaluator, estimator)
                    evaluator.finalize(writer, model.iter)
                    model.train()

        if scheduler is not None:
            scheduler.step()

    torch.save(model, os.path.join(log_dir, f'{tools.PYT_MODEL}-{model.iter}.{tools.PYT_EXT}'))
    torch.save(optimizer.state_dict(), os.path.join(log_dir, f'{tools.PYT_STATE}-{model.iter}.{tools.PYT_EXT}'))

    if val_set is not None and evaluator is not None:
        validate(model, val_set, evaluator, estimator)
        evaluator.finalize(writer, model.iter)

    return model
