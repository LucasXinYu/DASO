"""Real tiny-Qwen training/evaluation/recovery check; no downloaded model or GPU required."""
import argparse,csv,itertools,json,subprocess,sys,tempfile
from pathlib import Path
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""  # CPU engineering test; target GPU acceptance is separate.
import torch
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
from .core import write,read,controls


def fixture(root):
    root=Path(root);catalog=list(itertools.product(*[[f'<{c}_{i}>' for i in range(4)] for c in 'abc']))
    tok=Tokenizer(models.WordLevel({'[UNK]':0,'[EOS]':1,'[PAD]':2,'prompt':3},unk_token='[UNK]'));tok.pre_tokenizer=pre_tokenizers.Whitespace()
    hf=PreTrainedTokenizerFast(tokenizer_object=tok,unk_token='[UNK]',eos_token='[EOS]',pad_token='[PAD]')
    hf.add_tokens([f'<{c}_{i}>' for c in 'abc' for i in range(4)])
    cp=root/'sft';cp.mkdir(parents=True)
    torch.manual_seed(42)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=len(hf),hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=256,eos_token_id=1,pad_token_id=2))
    model.save_pretrained(cp);hf.save_pretrained(cp)
    for split in ('train','valid','test'):
        path=root/'data'/'Amazon'/split/'Office_Products.csv';path.parent.mkdir(parents=True)
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['user_id','history_item_sid','item_sid','item_id']);w.writeheader()
            for i in range(4):w.writerow({'user_id':f'{split}-{i}','history_item_sid':repr([''.join(catalog[i+1])]),'item_sid':''.join(catalog[i]),'item_id':i})
    info=root/'data'/'Amazon'/'info'/'Office_Products.txt';info.parent.mkdir(parents=True)
    info.write_text(''.join(''.join(x)+f'\titem{i}\t{i}\n' for i,x in enumerate(catalog)))
    return cp


def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='daso-smoke-') as d:
        root=Path(d);cp=fixture(root);proto=read(Path(__file__).parent/'protocol.json');proto['prospective']['prompt_batch']=2
        smoke_variants=('g0p0a0','g1p1a1','drop_terminal','active_only','raw_stats','opsd_sid','luffy_sid','prefix_rft_sid','bread_sid','g2rpo_a_sid','grpo_g25','sft_continue','v2_g0p0a1','v2_g1p1a1','v2_g1p1a1_beam','v2_opsd_sid','v2_luffy_sid','v2_prefix_rft_sid')
        for name in smoke_variants:
            cfg={'repo':str(root),'category':'Office_Products','variant':name,'seed':11,'sft':str(cp),
                 'output':str(root/name),'steps':2,'protocol':proto,'control':controls()[name],'engineering':True}
            path=root/(name+'.json');write(path,cfg)
            subprocess.run([sys.executable,'-m','revision.train','--config',str(path),'--engineering'],check=True)
            subprocess.run([sys.executable,'-m','revision.evaluate','--repo',str(root),'--category','Office_Products',
                '--checkpoint',str(root/name/'final'),'--output',str(root/(name+'-pred.jsonl')),'--engineering','--limit','2'],check=True)
            assert read(root/name/'complete.json')['steps']==2
            score=read(root/(name+'-pred.score.json'))
            assert 'lv0_recall@5' in score['level_recall'] and 'stratified' in score
        print(f'PASS {len(smoke_variants)} real tiny-Qwen objectives, checkpoints, and 50-beam metric/level/stratified export')
        # Resume from saved optimizer/RNG at step1 with the SAME total-step scheduler.
        import shutil
        cfg=read(root/'g1p1a1.json');cfg['output']=str(root/'resumed');path=root/'resumed.json';write(path,cfg)
        shutil.copytree(root/'g1p1a1'/'checkpoint-1',root/'resumed'/'checkpoint-1')
        subprocess.run([sys.executable,'-m','revision.train','--config',str(path),'--engineering'],check=True)
        from safetensors.torch import load_file
        a=load_file(str(root/'g1p1a1'/'final'/'model.safetensors'));b=load_file(str(root/'resumed'/'final'/'model.safetensors'))
        assert all(torch.equal(a[k],b[k]) for k in a),'Resumed weights differ'
        print('PASS bitwise checkpoint optimizer/RNG resume at fixed total steps')

if __name__=='__main__':run()
