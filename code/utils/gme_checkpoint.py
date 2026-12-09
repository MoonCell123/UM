"""Reconstruct the selected two-stage model from saved config and checkpoint."""
from architecture.gme_model import GMEModel


def build_model(run_config, checkpoint_payload, device):
    fields = ("target_dim", "projection_dropout", "d_inner", "d_attn", "n_classes", "droprate",
              "downstream_head", "mlp_hidden_dim", "gnn_hidden_dim", "gnn_layers",
              "student_router_hidden_dim", "student_router_temperature")
    options = {key: run_config[key] for key in fields if key in run_config}
    model = GMEModel(checkpoint_payload["input_dims"], **options).to(device)
    model.load_state_dict(checkpoint_payload["state_dict"], strict=True)
    model.selected_stage = checkpoint_payload.get("selected_stage", "stage2")
    model.eval()
    return model
