# FrequencyCT

**Paper:** Official PyTorch implementation of ["FrequencyCT: Frequency Domain Self-supervised Low-dose CT Denoising"](https://doi.org/10.48550/arXiv.2605.10583).

**Authors:** Guoquan Wei, Liu Shi*, Chong Chen, Qiegen Liu*

* The paper is under review.

**Abstract:** Despite extensive research on computed tomography (CT) denoising, few studies exploit projection-domain data characteristics to mitigate noise correlation. To bridge this gap, this work proposes FrequencyCT, a novel zero-shot self-supervised method for pseudo-sample generation in the frequency domain for low-dose CT denoising. Specifically, by exploiting observed projection-domain spectral tendencies under low-dose acquisition, a regional low-frequency anchoring technique is proposed. Applying phase-preserving noise and mask perturbations to the high-frequency region generates pseudo-samples for self-supervision. Driven by the approximate exponential correlation between noise variance of noisy projections and the underlying true signal, consistent data truncation is applied to the generated samples to stabilize optimization gradients. Evaluation results on multiple public and real datasets confirm the application potential of this research, which provides an innovative perspective on pseudo-sample generation for the field of denoising. The code is available at: [https://github.com/yqx7150/FrequencyCT](https://github.com/yqx7150/FrequencyCT).

## The Training and Inference of FrequencyCT
![fig1](image/fig1.png)
![fig2](image/fig2.png)

## Experimental Results
![fig3](image/fig3.png)
![fig4](image/fig4.png)

---

## Repository Structure

```text
FrequencyCT/
├── demo_data/               # Bundled 25%-dose demo slices (L067 & L506)
│   ├── dose_1_4/
│   │   ├── proj_test/
│   │   └── img_test/
│   └── img_miu_test/
├── frequencyct/
│   ├── __init__.py          # Package exports
│   ├── config.py            # Hyperparameter configuration (FrequencyCTConfig)
│   ├── io.py                # .npy I/O and tensor shape utilities
│   ├── model.py             # Lightweight convolutional denoising network (FrequencyCTNet)
│   ├── pseudo_samples.py    # Fourier-domain PPNP and PPMP pseudo-sample generation
│   ├── trainer.py           # Zero-shot truncated training and full-range inference
│   ├── reconstruction.py    # Torch-Radon fan-beam FBP and attenuation-to-pixel conversion
│   ├── evaluation.py        # PSNR, SSIM, RMSE evaluation and comparison visualization
│   ├── dataset.py           # Paired low-dose and full-dose dataset discovery
│   └── cli.py               # Command-line interface
├── image/                   # Figures shown in this README (fig1.png - fig4.png)
├── run.py                   # Entry-point script
└── requirements.txt         # Core Python dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Quick Demo

The repository includes 4 bundled 25%-dose Mayo2016 demo slices (`L067`: `193`, `227`; `L506`: `161`, `324`) under `./demo_data`. Run the default demo directly with:

```bash
python run.py
```

### 2. Dataset Evaluation

```bash
python run.py \
  --ld-projection-root /path/to/dose_10pct/proj_test \
  --ld-image-root /path/to/dose_10pct/img_test \
  --fd-image-root /path/to/full_dose/img_miu_test \
  --output-dir ./outputs/mayo2016_10pct \
  --device cuda:0
```

## Citation

If you find this work helpful for your research, please consider citing:

```bibtex
@article{wei2026frequencyct,
  title={FrequencyCT: Frequency Domain Self-supervised Low-dose CT Denoising},
  author={Wei, Guoquan and Shi, Liu and Chen, Chong and Liu, Qiegen},
  journal={arXiv preprint arXiv:2605.10583},
  year={2026}
}
```

## Acknowledgements

This codebase is built upon [Pixel2Pixel](https://github.com/qingma2016/Pixel2Pixel) and [IPDM](https://github.com/LFY1998/IPDM-PyTorch). We sincerely thank the authors for generously open-sourcing their code and making it available to the community.

---

## Other Related Projects
  * Generative Modeling in Sinogram Domain for Sparse-view CT Reconstruction      
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/document/10233041)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/GMSD)

  * One Sample Diffusion Model in Projection Domain for Low-Dose CT Imaging  
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/abstract/document/10506793)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/OSDM)

  * Iterative Reconstruction for Low-Dose CT using Deep Gradient Priors of Generative Model  
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/abstract/document/9703672)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/EASEL)   [<font size=5>**[PPT]**</font>](https://github.com/yqx7150/HGGDP/tree/master/Slide)
    
  * REDAEP: Robust and Enhanced Denoising Autoencoding Prior for Sparse-View CT Reconstruction  
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/document/9076295)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/REDAEP)   [<font size=5>**[PPT]**</font>](https://github.com/yqx7150/HGGDP/tree/master/Slide)

  * Wavelet-improved score-based generative model for medical imaging  
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/abstract/document/10288274)

  * 基于深度能量模型的低剂量CT重建  
[<font size=5>**[Paper]**</font>](http://cttacn.org.cn/cn/article/doi/10.15953/j.ctta.2021.077)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/EBM-LDCT)  

  * Stage-by-stage Wavelet Optimization Refinement Diffusion Model for Sparse-view CT Reconstruction  
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/abstract/document/10403850)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/SWORD)

  * Dual-Domain Collaborative Diffusion Sampling for Multi-Source Stationary Computed Tomography Reconstruction  
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/document/10577271)   [<font size=5>**[Code]**</font>](https://github.com/lizrzr/DCDS-Dual-domain_Collaborative_Diffusion_Sampling)

  * Low-rank Angular Prior Guided Multi-diffusion Model for Few-shot Low-dose CT Reconstruction     
[<font size=5>**[Paper]**</font>](https://ieeexplore.ieee.org/abstract/document/10776993)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/PHD)

  * Physics-informed DeepCT: Sinogram Wavelet Decomposition Meets Masked Diffusion  
[<font size=5>**[Paper]**</font>](https://arxiv.org/abs/2501.09935)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/SWARM)    
                    
  * MSDiff: Multi-Scale Diffusion Model for Ultra-Sparse View CT Reconstruction  
[<font size=5>**[Paper]**</font>](https://arxiv.org/pdf/2405.05763)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/MSDiff)

  * Ordered-subsets Multi-diffusion Model for Sparse-view CT Reconstruction      
[<font size=5>**[Paper]**</font>](https://arxiv.org/abs/2505.09985)
                          
  * Virtual-mask Informed Prior for Sparse-view Dual-Energy CT Reconstruction  
[<font size=5>**[Paper]**</font>](https://arxiv.org/abs/2504.07753)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/VIP-DECT)

  * Raw_data_generation  [<font size=5>**[Code]**</font>](https://github.com/yqx7150/Raw_data_generation)

  * PRO: Projection Domain Synthesis for CT Imaging  [<font size=5>**[Paper]**</font>](https://arxiv.org/pdf/2506.13443)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/PRO)
       
  * UniSino: Physics-Driven Foundational Model for Universal CT Sinogram Standardization  [<font size=5>**[Paper]**</font>](https://arxiv.org/abs/2508.17816)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/UniSino)

  * Diffusion Models for Medical Imaging
[<font size=5>**[Paper]**</font>](https://github.com/yqx7150/Diffusion-Models-for-Medical-Imaging)   [<font size=5>**[Code]**</font>](https://github.com/yqx7150/Diffusion-Models-for-Medical-Imaging)   [<font size=5>**[PPT]**</font>](https://github.com/yqx7150/HKGM/tree/main/PPT)
