#!/usr/bin/env python3
"""Shared-GPU H3 dedicated FL2VA keyframes: sequence parallel attention, FSDP, full checkpoint precision."""
import argparse
import datetime
import faulthandler
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from h3_guidance import guidance_options, request_signature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/VideoX-Fun'))
RANK = int(os.environ.get('RANK', '0'))
LOCAL_RANK = int(os.environ.get('LOCAL_RANK', '0'))
WORLD_SIZE = int(os.environ.get('WORLD_SIZE', '1'))

def log(event, **kw):
    print(json.dumps({'time': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'rank': RANK, 'event': event, **kw}), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', nargs='+', required=True)
    p.add_argument('--memory-gib', type=float, default=40)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=20261026)
    p.add_argument('--candidate', default='sp_v1')
    p.add_argument('--job-dir', type=Path, default=ROOT/'config/jobs', help='Immutable request directory; default retains legacy jobs')
    p.add_argument('--test-attention-only', action='store_true')
    p.add_argument('--ulysses-degree', type=int, default=WORLD_SIZE)
    p.add_argument('--resume', action='store_true', help='Resume only a matching saved request')
    a = p.parse_args()
    assert WORLD_SIZE > 1 and WORLD_SIZE % a.ulysses_degree == 0 and 56 % a.ulysses_degree == 0
    faulthandler.register(signal.SIGUSR1, all_threads=False)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('VIDEOX_FA_VERSION', '3')
    os.environ.setdefault('NCCL_CUMEM_ENABLE', '0')
    os.environ.setdefault('NCCL_NVLS_ENABLE', '0')
    # On this fragmented shared host, NumPy huge-page allocation spent minutes in
    # kernel compaction while stacking reference frames. Ordinary pages preserve values.
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    import numpy as np
    import torch
    import torch.distributed as dist
    torch.set_num_threads(6)
    torch.cuda.set_device(LOCAL_RANK)
    free, total = torch.cuda.mem_get_info()
    cap = int(a.memory_gib * 2**30)
    if free < cap + 5 * 2**30:
        raise RuntimeError(f'Rank {RANK}: free {free/2**30:.1f} GiB below cap + 5 GiB reserve')
    torch.cuda.set_per_process_memory_fraction(cap / total)
    from videox_fun.dist import set_multi_gpus_devices, shard_model
    device = set_multi_gpus_devices(a.ulysses_degree, WORLD_SIZE // a.ulysses_degree)
    log('start', pid=os.getpid(), physical_gpus=os.environ.get('CUDA_VISIBLE_DEVICES'),
        free_gib=free/2**30, memory_cap_gib=a.memory_gib, world_size=WORLD_SIZE,
        ulysses_degree=a.ulysses_degree, ring_degree=WORLD_SIZE//a.ulysses_degree)
    from xfuser.core.long_ctx_attention import xFuserLongContextAttention
    from yunchang.kernels import AttnType
    if a.test_attention_only:
        torch.manual_seed(123)
        q=torch.randn(1, 512*WORLD_SIZE, 56, 128, device=device, dtype=torch.bfloat16)
        k=torch.randn_like(q);v=torch.randn_like(q)
        start=RANK*512;stop=start+512
        attn=xFuserLongContextAttention(attn_type=AttnType.FA3)
        with torch.inference_mode():
            result=attn(None,q[:,start:stop],k[:,start:stop],v[:,start:stop],dropout_p=0.0,causal=False)
            expected=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)[:,start:stop]
        error=(result-expected).abs().float()
        log('attention_test', max_abs=float(error.max()), mean_abs=float(error.mean()))
        assert float(error.max())<0.02 and float(error.mean())<0.001
        dist.barrier();dist.destroy_process_group();return
    from videox_fun.models import (MiniMaxH3Transformer3DModel, AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio, Qwen2TokenizerFast, Qwen3VLProcessor,
        Qwen3VLForConditionalGeneration)
    from videox_fun.pipeline import MiniMaxH3Pipeline, MiniMaxH3VideoReference, MiniMaxH3ImageReference
    from videox_fun.utils import MiniMaxH3Scheduler, save_videos_with_audio_grid
    from videox_fun.dist.fsdp import offload_components_cpu
    model=str(ROOT/'checkpoints/MiniMax-H3/FL2VA');dtype=torch.bfloat16
    log('load_transformer')
    transformer=MiniMaxH3Transformer3DModel.from_pretrained(model,low_cpu_mem_usage=True,torch_dtype=dtype)
    transformer.enable_multi_gpus_inference()
    fp32_modules=[m for m in transformer.modules() if any(p.dtype==torch.float32 for p in m.parameters(recurse=False))]
    log('shard_transformer')
    transformer=shard_model(transformer,device_id=device,param_dtype=None,cast_dtype=False,
        module_to_wrapper=list(transformer.transformer_blocks),ignored_modules=fp32_modules,
        offload_to_cpu=True)
    log('load_text_encoder')
    text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(model+'/text_encoder',
        low_cpu_mem_usage=True,torch_dtype=dtype,attn_implementation='sdpa').eval()
    text_encoder.model=shard_model(text_encoder.model,device_id=device,param_dtype=dtype,
        module_to_wrapper=list(text_encoder.model.language_model.layers),offload_to_cpu=True)
    log('load_vaes')
    vae=AutoencoderKLMiniMaxH3.from_pretrained(model,low_cpu_mem_usage=True)
    audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(model,low_cpu_mem_usage=True)
    pipeline=MiniMaxH3Pipeline(vae=vae,audio_vae=audio_vae,text_encoder=text_encoder,
        tokenizer=Qwen2TokenizerFast.from_pretrained(model+'/tokenizer'),
        processor=Qwen3VLProcessor.from_pretrained(model+'/processor'),transformer=transformer,
        scheduler=MiniMaxH3Scheduler.from_pretrained(model,subfolder='scheduler'),
        audio_scheduler=MiniMaxH3Scheduler.from_pretrained(model,subfolder='audio_scheduler'))
    offload_components_cpu(pipeline,device,['vae','audio_vae'])
    current_job={}
    cache_dir=ROOT/'.cache/conditioning';cache_dir.mkdir(parents=True,exist_ok=True)
    def wrap_stage(name):
        original=getattr(pipeline,name)
        @functools.wraps(original)
        def wrapped(*args,**kwargs):
            log('stage_started',stage=name);started=time.monotonic()
            # Cache only CPU tensors from the unchanged public encoders, keyed by full input hashes.
            key=current_job.get('cache_key')
            cache=cache_dir/f'{key}_{name}.pt'
            if name=='encode_reference_latents' and cache.exists():
                result=torch.load(cache,map_location='cpu',weights_only=True)
                log('conditioning_cache_hit',stage=name)
            else:
                result=original(*args,**kwargs)
                if RANK==0 and name=='encode_reference_latents':
                    torch.save(result,cache)
            log('stage_finished',stage=name,elapsed=time.monotonic()-started)
            return result
        setattr(pipeline,name,wrapped)
    for name in ['encode_prompt','encode_keyframes','decode_latents','decode_audio_latents']:
        wrap_stage(name)
    # Record early block timings to distinguish compute progress from a stalled worker.
    block_start={}
    for index,block in enumerate(pipeline.transformer.module.transformer_blocks):
        if index not in [0,9,19,29,39,49]:continue
        def pre(m,args,index=index):block_start[index]=time.monotonic()
        def post(m,args,out,index=index):
            if RANK==0:log('block_finished',block=index,elapsed=time.monotonic()-block_start[index])
        block.register_forward_pre_hook(pre);block.register_forward_hook(post)
    log('pipeline_ready')
    for sample_index,sample_id in enumerate(a.ids):
        job_path=a.job_dir/f'{sample_id}.json'
        deadline=time.monotonic()+7200
        while not job_path.exists():
            if time.monotonic()>deadline:raise TimeoutError(job_path)
            time.sleep(5)
        job=json.loads(job_path.read_text());prompt=Path(job['prompt_file']).read_text()
        guidance = guidance_options(job)
        assert job.get('model_variant')=='FL2VA', 'Wrong checkpoint family'
        if 'input_sha256' in job:
            for key,field in [('conditioning','source_video'),('source','source_review_video'),('human_first_frame','human_first_frame'),('prompt','prompt_file')]:
                if key in job['input_sha256']:
                    actual=hashlib.sha256(Path(job[field]).read_bytes()).hexdigest()
                    if actual!=job['input_sha256'][key]:raise ValueError(f'Frozen input changed: {sample_id} {field}')
        frames=max(124,17*math.ceil((job['duration_seconds']*24-5)/17)+5)
        if frames>360:raise ValueError('Source exceeds the native 15 second output limit')
        height,width=job['height'],job['width'];seed=a.seed+sample_index
        outdir=ROOT/'outputs/candidates'/sample_id;outdir.mkdir(parents=True,exist_ok=True)
        output=outdir/f'{a.candidate}_seed{seed}.mp4'
        from PIL import Image
        assert job['model_variant']=='FL2VA'
        reference_mode=job['reference_mode']
        assert reference_mode in ['first_frame','first_last_frame']
        refs=[];held_frames=0
        keyframe_args={'image':Image.open(job['human_first_frame']).convert('RGB')}
        if reference_mode=='first_last_frame':
            last=Path(job['human_last_frame'])
            assert hashlib.sha256(last.read_bytes()).hexdigest()==job['input_sha256']['human_last_frame']
            assert job['last_frame_review']['decision']=='pass'
            keyframe_args['last_image']=Image.open(last).convert('RGB')
        digest=hashlib.sha256()
        for path in [job['source_video'],job['human_first_frame']]:digest.update(Path(path).read_bytes())
        digest.update(json.dumps({'frames':frames,'implementation':'videox_4b7b6402_original_fl2va_keyframe_v1'}).encode())
        # Preserve legacy video/image fingerprints for exact resume compatibility.
        if reference_mode != 'video_image':digest.update(reference_mode.encode())
        for event in job.get('event_images',[]):digest.update(Path(event['path']).read_bytes())
        if 'human_last_frame' in job:digest.update(Path(job['human_last_frame']).read_bytes())
        current_job['cache_key']=digest.hexdigest()
        record=dict(sample_id=sample_id,source_video=job['source_video'],human_first_frame=job['human_first_frame'],
            prompt=prompt,frames=frames,fps=24,source_final_hold_frames=held_frames,height=height,width=width,steps=a.steps,seed=seed,
            model=model,world_size=WORLD_SIZE,ulysses_degree=a.ulysses_degree,ring_degree=WORLD_SIZE//a.ulysses_degree,attention='FlashAttention3 BF16',quantization=None,
            checkpoint_precision='original mixed BF16/FP32',memory_mode='FSDP CPU offload',
            memory_cap_gib=a.memory_gib,acceptance='pending',output=str(output))
        record.update(job_config=str(job_path.resolve()), job_snapshot=job,
                      reference_mode=reference_mode,
                      source_review_video=job.get('source_review_video',job['source_video']),
                      motion_policy=job.get('motion_policy','strict_replay_v1'))
        record.update(guidance)
        signature=request_signature({'conditioning':current_job['cache_key'],'prompt':prompt,
            'frames':frames,'height':height,'width':width,'steps':a.steps,'seed':seed,'model':model},guidance)
        record['request_signature']=signature
        output_state=[None]
        if RANK==0:
            from output_artifacts import prepare_output
            output_state[0]=prepare_output(output,signature,frames,width,height)
            log('output_slot',path=str(output),**output_state[0])
        dist.broadcast_object_list(output_state,src=0)
        if output_state[0]['state']=='skip_verified':continue
        resume_state=None
        progress_path=outdir/f'{a.candidate}_progress.pt'
        if a.resume and progress_path.exists():
            resume_state=torch.load(progress_path,map_location='cpu',weights_only=True)
            if resume_state.get('request_signature') != signature:
                raise ValueError('Checkpoint request signature mismatch; refusing to resume')
            log('resuming',sample=sample_id,completed_steps=resume_state['step'])
        if RANK==0:output.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
        start=time.monotonic();log('generation_started',sample=sample_id,frames=frames)
        def progress(pipe,step,timestep,kwargs):
            torch.cuda.synchronize()
            log('denoise_step',sample=sample_id,step=int(step)+1,elapsed=time.monotonic()-start,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
            if RANK==0:
                # Save both modalities for diagnostics and future resume support; never count as video output.
                save={'step':int(step)+1,'steps':a.steps,'sample_id':sample_id,
                    'request_signature':signature,
                    'latents':kwargs['latents'].cpu(),'audio_latents':kwargs['audio_latents'].cpu()}
                tmp=outdir/f'{a.candidate}_progress.tmp';torch.save(save,tmp)
                tmp.replace(outdir/f'{a.candidate}_progress.pt')
            return kwargs
        with torch.inference_mode():
            result=pipeline(prompt=prompt,**keyframe_args,height=height,width=width,num_frames=frames,
                num_inference_steps=a.steps,**guidance,generator=torch.Generator(device=device).manual_seed(seed),
                output_type='pt',callback_on_step_end=progress,callback_on_step_end_tensor_inputs=['latents','audio_latents'],resume_state=resume_state)
        # Allocated tensors alone underestimate the allocator cap needed on a
        # shared GPU. Record reserved memory separately, without changing inference.
        log('memory_after_decode', sample=sample_id, memory_cap_gib=a.memory_gib,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
            current_reserved_gib=torch.cuda.memory_reserved()/2**30)
        if RANK==0:
            temporary_output=output.with_name(f'{output.stem}.writing.mp4')
            save_videos_with_audio_grid(result.videos,result.audio,str(temporary_output),fps=24,audio_sample_rate=result.sampling_rate)
            temporary_output.replace(output)
            record['elapsed_seconds']=time.monotonic()-start
            record['peak_vram_gib']=torch.cuda.max_memory_allocated()/2**30
            record['peak_reserved_vram_gib']=torch.cuda.max_memory_reserved()/2**30
            record['memory_measurement_scope']='rank 0; per-rank post-decode measurements are in the run log; allocator reservations exclude CUDA/NCCL memory'
            temporary_metadata=output.with_suffix('.json.tmp')
            temporary_metadata.write_text(json.dumps(record,indent=2)+'\n');temporary_metadata.replace(output.with_suffix('.json'))
            log('candidate_saved',output=str(output),elapsed=record['elapsed_seconds'])
        dist.barrier();del refs,result;torch.cuda.empty_cache()
    dist.destroy_process_group()

if __name__=='__main__':main()
