import numpy as np
import librosa
import soundfile as sf
from scipy.signal import lfilter
import noisereduce as nr
from scipy.signal import butter
#to load audio file
def load_audio(file_path):
    audio,sample_rate=sf.read("vijay_sagar.wav") 
    return audio,sample_rate

#to save audio
def save_audio(output_path,audio,sample_rate):
    sf.write(output_path,audio,sample_rate)
    
def adaptive_noise_reduction(audio,sample_rate):
    return nr.reduce_noise(y=audio,sr=sample_rate)

#Pitch shifting
def pitch_shift(audio,sample_rate,pitch_factor):
    return librosa.effects.pitch_shift(audio,sr=sample_rate, n_steps=pitch_factor)

#to modulate voice
def tremolo(audio,sample_rate,mod_freq=4.0,mod_depth=0.2):
    t=np.linspace(0,len(audio)/sample_rate,num=len(audio))
    modulator=1+mod_depth*np.sin(2*np.pi*mod_freq*t)
    return audio*modulator

#high pass filter
def high_pass_filter(audio,sample_rate,cutoff=50,order=3):
    nyquist=0.5*sample_rate
    norm_cutoff=cutoff/nyquist
    b,a=butter(order,norm_cutoff,btype='high',analog=False)
    return lfilter(b,a,audio)

#to convert child voice
def child_voice(audio,sample_rate):
    pitched_audio=pitch_shift(audio,sample_rate,pitch_factor=5)  
    return librosa.effects.time_stretch(pitched_audio,rate=1.2)    

#to converting robot voice
def robot_voice(audio,sample_rate):
    pitched_audio=pitch_shift(audio,sample_rate,pitch_factor=-4) 
    digital_audio=np.round(pitched_audio*16)/16                    
    return digital_audio

#voice changer system
def voice_changer(input_file,output_file,voice_type='normal',pitch_factor=3.5,mod_freq=3.0,mod_depth=0.2,apply_filter=False):
    audio,sample_rate=load_audio(input_file)
    if voice_type=='child':
        audio=child_voice(audio,sample_rate)
        
    elif voice_type=='robot':
        audio=robot_voice(audio,sample_rate)
    else:
        audio=pitch_shift(audio,sample_rate,pitch_factor)
        audio=tremolo(audio,sample_rate,mod_freq,mod_depth)
    
    if apply_filter:
        audio=high_pass_filter(audio,sample_rate)
    save_audio(output_file,audio,sample_rate)

voice_changer('input_audio.wav','vijaysagar.wav', voice_type='child', apply_filter=True)
