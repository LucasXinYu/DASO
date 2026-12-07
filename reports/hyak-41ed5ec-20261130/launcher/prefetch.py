"""Download and pin public base models on CPU before allocating training GPUs."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root=Path('/mmfs1/gscratch/krishna/xunmei/daso_execution_20261130')
for size in ('1.5B','3B'):
    model='Qwen/Qwen2.5-'+size+'-Instruct'
    first=root/'acceptance/sft'/('Office_Products-'+size)/'base-model.json'
    revision=json.loads(first.read_text())['revision'] if first.exists() else HfApi().model_info(model).sha
    for category in ('Office_Products','Industrial_and_Scientific'):
        p=root/'acceptance/sft'/(category+'-'+size)/'base-model.json'
        payload={'model':model,'revision':revision}
        if p.exists() and json.loads(p.read_text())!=payload:
            raise RuntimeError('Refusing to change frozen model revision: '+str(p))
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(payload,indent=2)+'\n')
    print(model,revision,flush=True)
    snapshot_download(model,revision=revision,max_workers=2)
