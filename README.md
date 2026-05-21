## Usage

1. Prepare Environment. Please run the command below to install packages.

   ~~~bash
   pip install -r requirements.txt
   ~~~

2. Prepare Data. You can obtain the well pre-processed datasets from Time-Series-Library [[Google Drive\]](https://drive.google.com/file/d/1C89grm0nkDBMZZem4pj6TI8UpKtz9o7p/view?usp=sharing) and DUET ([Google Drive](https://drive.google.com/file/d/1vgpOmAygokoUt235piWKUjfwao6KwLv7/view?usp=drive_link) or [Baidu Drive](https://pan.baidu.com/s/1ycq7ufOD2eFOjDkjr0BfSg?pwd=bpry)), Then place the downloaded data in the folder`./dataset`. 

3. Train the model. You can reproduce the experiment results as the following example.

   ~~~
   bash ./scripts/ETTh1.sh
   ~~~

## Acknowledgements

We appreciate the following resources a lot for their valuable code and datasets:

- Time-Series-Library (https://github.com/thuml/Time-Series-Library)
- DUET (https://github.com/decisionintelligence/DUET)
- Pathformer (https://github.com/decisionintelligence/pathformer)
- TOTEM (https://github.com/SaberaTalukder/TOTEM)

