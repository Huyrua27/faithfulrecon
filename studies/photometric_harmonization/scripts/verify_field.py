"""Verify CPU training replay, inference replay, masks and the released example."""
import json
import sys
from pathlib import Path
from field_predictor import Observation, digest, load_model, torch


def verify(root):
    out=root/"outputs/teammate_extension/prototype"
    repeat=root/"work/field-training-repeat/outputs/teammate_extension/prototype"
    a=load_model(out/"checkpoint.pt")
    b=load_model(repeat/"checkpoint.pt")
    assert all(torch.equal(t,b.state_dict()[k]) for k,t in a.state_dict().items())
    assert (out/"validation.csv").read_bytes()==(repeat/"validation.csv").read_bytes()
    obs=Observation(out/"sample_inputs.npz")
    assert digest(out/"sample_inputs.npz")==digest(root/"work/field-observations/scan63/mixed/inputs.npz")
    for i in obs.ids:
        name=f"{i:03}.png"
        assert digest(root/"work/field-sample-predicted"/name)==digest(root/"work/field-exports/scan63/predicted"/name)
    j=next(j for j in range(len(obs.ids)) if j!=obs.anchor)
    obs.enabled[j]=False
    obs.gain[j]=0
    with torch.no_grad():
        field=obs.field(a)
        rgb,_=obs.render(field)
    assert field[j].abs().max()==0 and torch.equal(rgb[j],obs.raw[j])
    assert torch.equal(rgb[obs.anchor],obs.raw[obs.anchor])
    assert digest(out/"field_predictor.py")==digest(Path(__file__).with_name("field_predictor.py"))
    validation=json.loads((out/"training.json").read_text())
    assert digest(out/"field_predictor.py")==validation["source_sha256"]
    stats=dict(identical_selected_state_tensors=True,identical_validation_and_loss_csv=True,
        selected_step=validation["selected_step"],demo_source_and_weights_verified=True,
        independently_exported_identical_pngs=len(obs.ids),disconnected_identity_check=True,
        release_source_sha256=digest(out/"field_predictor.py"),checkpoint_sha256=digest(out/"checkpoint.pt"))
    (out/"verification.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]))
