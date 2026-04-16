import numpy as np
import torch
import torch.multiprocessing
from tqdm import tqdm
import pdb
from ..get_encoder import get_encoder

torch.multiprocessing.set_sharing_strategy("file_system")

@torch.no_grad()
def extract_patch_features_from_dataloader(model, dataloader, intermediate_layers=None):
    """Uses model to extract features+labels from images iterated over the dataloader.

    Args:
        model (torch.nn): torch.nn CNN/VIT architecture with pretrained weights that extracts d-dim features.
        dataloader (torch.utils.data.DataLoader): torch.utils.data.DataLoader object of N images.
        intermediate_layers (list, optional): List of layer indices to extract intermediate embeddings from.
            E.g., [6, 12, 18, 24] for UNI2 (24 layers total). Uses timm's get_intermediate_layers().
            If None, only final embeddings are extracted.

    Returns:
        dict: Dictionary object that contains:
            - "embeddings": [N x D]-dim np.array of final feature embeddings
            - "labels": [N x 1]-dim np.array of labels
            - "intermediate_embeddings": (optional) dict mapping layer indices to [N x num_tokens x D]-dim np.arrays
              containing all tokens (CLS + patch tokens). Only present if intermediate_layers is specified.

    """
    all_embeddings, all_labels = [], []
    batch_size = dataloader.batch_size
    device = next(model.parameters())[0].device
    
    # Initialize storage for intermediate embeddings if requested
    if intermediate_layers is not None:
        all_intermediate = {layer_idx: [] for layer_idx in intermediate_layers}
    
    for batch_idx, (batch, target) in tqdm(
        enumerate(dataloader), total=len(dataloader)
    ):
        remaining = batch.shape[0]
        if remaining != batch_size:
            _ = torch.zeros((batch_size - remaining,) + batch.shape[1:]).type(
                batch.type()
            )
            batch = torch.vstack([batch, _])

        batch = batch.to(device)
        with torch.inference_mode():
            # Extract final embeddings
            embeddings = model(batch).detach().cpu()[:remaining, :].cpu()
            labels = target.numpy()[:remaining]
            assert not torch.isnan(embeddings).any()
            
            # Extract intermediate layer embeddings if requested
            if intermediate_layers is not None:
                intermediate_outputs = model.get_intermediate_layers(
                    batch, 
                    n=intermediate_layers,
                    reshape=False,
                    return_prefix_tokens=True  # include CLS and register tokens
                )
                for idx, layer_idx in enumerate(intermediate_layers):
                    # Get all tokens from each intermediate layer: [batch, num_tokens, embed_dim]
                    all_tokens = intermediate_outputs[idx][:remaining, :, :].detach().cpu()
                    all_intermediate[layer_idx].append(all_tokens)

        all_embeddings.append(embeddings)
        all_labels.append(labels)

    asset_dict = {
        "embeddings": np.vstack(all_embeddings).astype(np.float32),
        "labels": np.concatenate(all_labels),
    }
    
    # Add intermediate embeddings to output if requested
    if intermediate_layers is not None:
        asset_dict["intermediate_embeddings"] = {
            layer_idx: np.concatenate(all_intermediate[layer_idx], axis=0).astype(np.float32)
            for layer_idx in intermediate_layers
        }
    pdb.set_trace()

    return asset_dict
