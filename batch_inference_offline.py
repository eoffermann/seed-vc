import os
import sys
import glob
import time
import argparse

# Determine project root (parent of seed-vc/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Add project root to path for module imports
sys.path.insert(0, _PROJECT_ROOT)

import torch
import torchaudio
import librosa
import yaml
import numpy as np

os.environ['HF_HUB_CACHE'] = os.path.join(_PROJECT_ROOT, 'checkpoints/hf_cache')
os.environ['HF_HUB_OFFLINE'] = '1'  # Use cached models, no internet
import warnings
warnings.simplefilter('ignore')

from modules.commons import *
from modules.commons import str2bool
from hf_utils import load_custom_model_from_hf

# Device setup
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def load_models(checkpoint_path, config_path):
    from modules.audio import mel_spectrogram
    from modules.campplus.DTDNN import CAMPPlus
    from modules.bigvgan import bigvgan
    from transformers import AutoFeatureExtractor, WhisperModel

    config = yaml.safe_load(open(config_path, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = 'DiT'
    model = build_model(model_params, stage="DiT")
    sr = config["preprocess_params"]["sr"]

    # Load checkpoints
    model, _, _, _ = load_checkpoint(
        model, None, checkpoint_path,
        load_only_params=True, ignore_modules=[], is_distributed=False,
    )
    for key in model:
        model[key].eval()
        model[key].to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    # Load additional modules
    campplus_ckpt_path = load_custom_model_from_hf(
        "funasr/campplus", "campplus_cn_common.bin", config_filename=None
    )
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval()
    campplus_model.to(device)

    # Vocoder
    bigvgan_name = model_params.vocoder.name
    bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
    bigvgan_model.remove_weight_norm()
    bigvgan_model = bigvgan_model.eval().to(device)
    vocoder_fn = bigvgan_model

    # Whisper
    whisper_name = model_params.speech_tokenizer.name
    whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16).to(device)
    del whisper_model.decoder
    whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

    def semantic_fn(waves_16k):
        ori_inputs = whisper_feature_extractor(
            [waves_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt", return_attention_mask=True
        )
        ori_input_features = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)
        with torch.no_grad():
            ori_outputs = whisper_model.encoder(
                ori_input_features.to(whisper_model.encoder.dtype),
                head_mask=None, output_attentions=False,
                output_hidden_states=False, return_dict=True,
            )
        S_ori = ori_outputs.last_hidden_state.to(torch.float32)
        S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
        return S_ori

    # Mel
    mel_fn_args = {
        "n_fft": config['preprocess_params']['spect_params']['n_fft'],
        "win_size": config['preprocess_params']['spect_params']['win_length'],
        "hop_size": config['preprocess_params']['spect_params']['hop_length'],
        "num_mels": config['preprocess_params']['spect_params']['n_mels'],
        "sampling_rate": sr,
        "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
        "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
        "center": False
    }
    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

    return model, semantic_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args


def crossfade(chunk1, chunk2, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


@torch.no_grad()
def precompute_reference(ref_path, model, semantic_fn, campplus_model, to_mel, mel_fn_args, device):
    """Precompute all reference-voice features — call ONCE, reuse for all source files."""
    sr = mel_fn_args['sampling_rate']
    sr_model = 22050
    ref_audio = librosa.load(ref_path, sr=sr)[0]
    ref_audio = torch.tensor(ref_audio[:sr_model * 25]).unsqueeze(0).float().to(device)

    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr_model, 16000)
    S_ori = semantic_fn(ori_waves_16k)
    mel2 = to_mel(ref_audio.to(device).float())
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    feat2 = torchaudio.compliance.kaldi.fbank(ori_waves_16k,
                                              num_mel_bins=80, dither=0,
                                              sample_frequency=16000)
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    prompt_condition, _, _, _, _ = model.length_regulator(
        S_ori, ylens=target2_lengths, n_quantizers=3, f0=None)

    hop_length = 256
    max_context_window = sr_model // hop_length * 30 - mel2.size(2)
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length

    return {
        'prompt_condition': prompt_condition,
        'mel2': mel2,
        'style2': style2,
        'target2_lengths': target2_lengths,
        'prompt_mel_frames': mel2.size(2),
        'max_context_window': max_context_window,
        'overlap_frame_len': overlap_frame_len,
        'overlap_wave_len': overlap_wave_len,
    }


@torch.no_grad()
def convert_one(model, semantic_fn, vocoder_fn, to_mel, mel_fn_args,
                source_path, ref_features, diffusion_steps=25, length_adjust=1.0,
                inference_cfg_rate=0.7, fp16=False):

    sr = mel_fn_args['sampling_rate']
    source_audio = librosa.load(source_path, sr=sr)[0]
    sr_model = 22050
    hop_length = 256

    source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)

    # Unpack precomputed reference features
    prompt_condition = ref_features['prompt_condition']
    mel2 = ref_features['mel2']
    style2 = ref_features['style2']
    prompt_mel_frames = ref_features['prompt_mel_frames']
    max_context_window = ref_features['max_context_window']
    overlap_frame_len = ref_features['overlap_frame_len']
    overlap_wave_len = ref_features['overlap_wave_len']

    # Semantic encoding of source
    converted_waves_16k = torchaudio.functional.resample(source_audio, sr_model, 16000)
    if converted_waves_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(converted_waves_16k)
    else:
        overlapping_time = 5
        S_alt_list = []
        buffer = None
        traversed_time = 0
        while traversed_time < converted_waves_16k.size(-1):
            if buffer is None:
                chunk = converted_waves_16k[:, traversed_time:traversed_time + 16000 * 30]
            else:
                chunk = torch.cat(
                    [buffer, converted_waves_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]],
                    dim=-1)
            S_alt_chunk = semantic_fn(chunk)
            if traversed_time == 0:
                S_alt_list.append(S_alt_chunk)
            else:
                S_alt_list.append(S_alt_chunk[:, 50 * overlapping_time:])
            buffer = chunk[:, -16000 * overlapping_time:]
            traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
        S_alt = torch.cat(S_alt_list, dim=1)

    mel = to_mel(source_audio.to(device).float())
    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)

    # Source length regulation
    cond, _, _, _, _ = model.length_regulator(S_alt, ylens=target_lengths,
                                               n_quantizers=3, f0=None)

    processed_frames = 0
    generated_wave_chunks = []

    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames:processed_frames + max_context_window]
        is_last_chunk = processed_frames + max_context_window >= cond.size(1)
        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
        with torch.autocast(device_type=device.type, dtype=torch.float16 if fp16 else torch.float32):
            vc_target = model.cfm.inference(cat_condition,
                                            torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                                            mel2, style2, None, diffusion_steps,
                                            inference_cfg_rate=inference_cfg_rate)
            vc_target = vc_target[:, :, prompt_mel_frames:]
        vc_wave = vocoder_fn(vc_target.float()).squeeze()
        vc_wave = vc_wave[None, :]
        if processed_frames == 0:
            if is_last_chunk:
                output_wave = vc_wave[0].cpu().numpy()
                generated_wave_chunks.append(output_wave)
                break
            output_wave = vc_wave[0, :-overlap_wave_len].cpu().numpy()
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last_chunk:
            output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            processed_frames += vc_target.size(2) - overlap_frame_len
            break
        else:
            output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(),
                                    overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

    vc_wave = torch.tensor(np.concatenate(generated_wave_chunks))[None, :].float()
    return vc_wave.cpu(), sr_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=str, required=True,
                        help="Directory containing source wav files")
    parser.add_argument("--target", type=str, required=True,
                        help="Reference voice wav file")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for converted files")
    parser.add_argument("--diffusion-steps", type=int, default=25)
    parser.add_argument("--length-adjust", type=float, default=1.0)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.7)
    parser.add_argument("--fp16", action="store_true", default=None,
                        help="Use fp16 mixed precision (default: auto-enable on GPU)")
    parser.add_argument("--no-fp16", action="store_true",
                        help="Disable fp16 even on GPU")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    # Default paths relative to script (now inside seed-vc/, so go up one level for project root)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)  # parent of seed-vc/
    if args.checkpoint is None:
        args.checkpoint = os.path.join(project_dir, "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")
    if args.config is None:
        args.config = os.path.join(script_dir, "configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml")

    os.makedirs(args.output_dir, exist_ok=True)

    # Get all wav files
    wav_files = sorted(glob.glob(os.path.join(args.source_dir, "*.wav")))
    if not wav_files:
        print("No .wav files found in", args.source_dir)
        return

    # Load models once
    print("Loading models...", flush=True)
    t0 = time.time()
    model, semantic_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args = load_models(
        args.checkpoint, args.config
    )
    print(f"Models loaded in {time.time() - t0:.1f}s", flush=True)

    # Auto-detect fp16: enable on GPU unless --no-fp16
    if args.no_fp16:
        use_fp16 = False
    elif args.fp16 is not None:
        use_fp16 = args.fp16
    else:
        use_fp16 = (device.type == "cuda")
    if use_fp16:
        print("fp16 mixed precision enabled", flush=True)

    # Precompute reference voice features once
    print("Precomputing reference features...", flush=True)
    t_ref = time.time()
    ref_features = precompute_reference(
        args.target, model, semantic_fn, campplus_model, to_mel, mel_fn_args, device
    )
    print(f"Reference features ready in {time.time() - t_ref:.1f}s", flush=True)

    already_done = 0
    total = len(wav_files)
    for i, fpath in enumerate(wav_files):
        filename = os.path.basename(fpath)
        outpath = os.path.join(args.output_dir, filename)

        if os.path.exists(outpath):
            already_done += 1
            continue

        print(f"[{i+1}/{total}] Converting {filename} ...", flush=True)
        t1 = time.time()
        try:
            vc_wave, sr = convert_one(model, semantic_fn, vocoder_fn, to_mel, mel_fn_args,
                                       fpath, ref_features, args.diffusion_steps,
                                       args.length_adjust, args.inference_cfg_rate,
                                       fp16=use_fp16)
            torchaudio.save(outpath, vc_wave, sr)
            print(f"  -> Done in {time.time()-t1:.1f}s", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  -> Re-loading models...", flush=True)
            model, semantic_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args = load_models(
                args.checkpoint, args.config
            )
            continue

    done = total - already_done
    skipped = already_done
    print(f"\nFinished! Converted: {done}, Skipped (already exist): {skipped}, Total: {total}", flush=True)

if __name__ == "__main__":
    main()