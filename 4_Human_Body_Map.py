
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from audio_generator import (
    apply_fade,
    audio_to_wav_bytes,
    generate_binaural_beat,
    generate_sine_wave,
    generate_solfeggio_tone,
)
from frequency_visualizer import make_frequency_bar_chart
from research_engine import EVIDENCE_COLORS, EVIDENCE_ICONS, load_frequencies, search_frequencies
from shared_styles import inject_css, render_disclaimer, render_sidebar_header

inject_css()

@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_frequencies()

BODY_ORGAN_DB: Dict[str, Dict] = {'🧠 Crown / Pineal Gland': {'region': 'HEAD',
                            'emoji': '🧠',
                            'primary_hz': 963.0,
                            'primary_source': 'Traditional sound-therapy association',
                            'secondary_hz': [528.0, 417.0, 10.0],
                            'color': '#8B5CF6',
                            'function': 'Helps regulate circadian rhythm and is often associated with the pineal gland '
                                        'in traditional sound systems.',
                            'therapeutic_note': '963 Hz is a traditional Solfeggio association rather than a '
                                                'clinically validated organ-specific treatment. In this app, it is '
                                                'shown as a cultural and historical frequency claim. The evidence '
                                                'label keeps it clearly separated from experimental findings.',
                            'conditions': ['sleep', 'circadian rhythm', 'pineal', 'melatonin'],
                            'citation': 'Horowitz (2010) Walk on Water',
                            'waveform': 'solfeggio',
                            'audio_duration': 8},
 '🧠 Brain — Gamma / Cognition': {'region': 'HEAD',
                                 'emoji': '🧠',
                                 'primary_hz': 40.0,
                                 'primary_source': 'Experimental research',
                                 'secondary_hz': [10.0, 6.0, 2.0, 528.0],
                                 'color': '#8B5CF6',
                                 'function': 'Supports attention, sensory binding, and higher-order cognition.',
                                 'therapeutic_note': '40 Hz gamma stimulation is the best-supported brain frequency in '
                                                     'this map. Experimental work, including animal studies, links '
                                                     'gamma entrainment to measurable neural effects. Human trials are '
                                                     'still evolving, so it is presented as research rather than '
                                                     'treatment.',
                                 'conditions': ['alzheimer', 'memory', 'gamma cognition', 'focus', 'adhd'],
                                 'citation': 'Iaccarino et al. (2016) Nature 540:230-235',
                                 'waveform': 'sine',
                                 'audio_duration': 8},
 '🧠 Brain — Alpha / Relaxation': {'region': 'HEAD',
                                  'emoji': '🧠',
                                  'primary_hz': 10.0,
                                  'primary_source': 'Brainwave entrainment research',
                                  'secondary_hz': [6.0, 40.0, 2.0],
                                  'color': '#8B5CF6',
                                  'function': 'Supports relaxed wakefulness and calm focus.',
                                  'therapeutic_note': 'Alpha-band stimulation is widely studied in EEG and '
                                                      'neurofeedback contexts. The claim here is about brainwave-state '
                                                      'association, not disease cure. The app labels it as entrainment '
                                                      'research so users can distinguish it from stronger experimental '
                                                      'findings.',
                                  'conditions': ['relaxation', 'anxiety', 'stress', 'meditation'],
                                  'citation': 'Klimesch (1999) Brain Res Rev 29:169-195',
                                  'waveform': 'sine',
                                  'audio_duration': 8},
 '🧠 Brain — Theta / Meditation': {'region': 'HEAD',
                                  'emoji': '🧠',
                                  'primary_hz': 6.0,
                                  'primary_source': 'Brainwave entrainment research',
                                  'secondary_hz': [10.0, 2.0, 40.0],
                                  'color': '#8B5CF6',
                                  'function': 'Supports memory encoding, introspection, and meditative states.',
                                  'therapeutic_note': 'Theta rhythms are associated with navigation, memory, and '
                                                      'drowsy meditation states. Evidence supports state entrainment, '
                                                      'not a direct medical intervention. It belongs in the EEG and '
                                                      'relaxation category.',
                                  'conditions': ['meditation', 'memory', 'theta', 'hypnosis'],
                                  'citation': "O'Keefe & Recce (1993) Hippocampus",
                                  'waveform': 'sine',
                                  'audio_duration': 8},
 '🧠 Brain — Delta / Sleep': {'region': 'HEAD',
                             'emoji': '🧠',
                             'primary_hz': 2.0,
                             'primary_source': 'Experimental research',
                             'secondary_hz': [6.0, 10.0, 40.0],
                             'color': '#8B5CF6',
                             'function': 'Supports deep sleep physiology and restorative slow-wave activity.',
                             'therapeutic_note': 'Delta-band activity is linked with deep sleep and restoration. The '
                                                 'evidence label is experimental because the rhythm itself is well '
                                                 'described in neuroscience, while audio-based effects remain '
                                                 'indirect. For sub-audible values, the app uses binaural playback.',
                             'conditions': ['sleep', 'insomnia', 'deep sleep', 'delta'],
                             'citation': 'Tononi & Cirelli (2014) Cell 156:1164-1173',
                             'waveform': 'sine',
                             'audio_duration': 10},
 '🧠 Pituitary Gland': {'region': 'HEAD',
                       'emoji': '🧠',
                       'primary_hz': 483.0,
                       'primary_source': 'Sound therapy hypothesis',
                       'secondary_hz': [528.0, 639.0, 741.0],
                       'color': '#8B5CF6',
                       'function': 'Regulates multiple endocrine glands through hormone signaling.',
                       'therapeutic_note': '483 Hz appears in traditional sound-therapy literature, but not in '
                                           'validated pituitary-specific clinical trials. It is included as a '
                                           'hypothesis with a transparent evidence label. Use the badge to distinguish '
                                           'tradition from research.',
                       'conditions': ['pituitary', 'hormones', 'endocrine', 'fatigue'],
                       'citation': 'Dale (2009) The Subtle Body',
                       'waveform': 'solfeggio',
                       'audio_duration': 8},
 '🧠 Hypothalamus': {'region': 'HEAD',
                    'emoji': '🧠',
                    'primary_hz': 40.0,
                    'primary_source': 'Brainwave entrainment research',
                    'secondary_hz': [10.0, 6.0, 2.0],
                    'color': '#8B5CF6',
                    'function': 'Coordinates autonomic and endocrine regulation.',
                    'therapeutic_note': 'The hypothalamus is associated here with 40 Hz because of broad network-level '
                                        'brain research. That does not mean the frequency directly targets the organ '
                                        'in a clinical sense. It is best read as a research mapping, not a treatment '
                                        'claim.',
                    'conditions': ['stress', 'hormones', 'appetite', 'autonomic'],
                    'citation': 'Buzsáki & Wang (2012) Annu Rev Neurosci',
                    'waveform': 'sine',
                    'audio_duration': 8},
 '🧠 Eyes / Vision': {'region': 'HEAD',
                     'emoji': '🧠',
                     'primary_hz': 10.0,
                     'primary_source': 'Experimental research',
                     'secondary_hz': [40.0, 6.0, 2.0],
                     'color': '#8B5CF6',
                     'function': 'Translates light into visual perception.',
                     'therapeutic_note': 'Alpha-band activity is often associated with visual attention and sensory '
                                         'gating. The mapping is experimental and indirect, so the app labels it as '
                                         'such. It is a research reference, not a vision therapy tool.',
                     'conditions': ['vision', 'eyes', 'visual fatigue', 'eye strain'],
                     'citation': 'Klimesch (1999) Brain Res Rev',
                     'waveform': 'sine',
                     'audio_duration': 8},
 '🧠 Ears / Cochlea': {'region': 'HEAD',
                      'emoji': '🧠',
                      'primary_hz': 40.0,
                      'primary_source': 'Experimental research',
                      'secondary_hz': [10.0, 6.0, 2.0],
                      'color': '#8B5CF6',
                      'function': 'Converts sound vibrations into neural signals.',
                      'therapeutic_note': 'Auditory system research supports gamma-band relevance in sensory '
                                          'processing. The frequency mapping is therefore shown as an experimental '
                                          'association. It should not be interpreted as a medical treatment for '
                                          'hearing loss.',
                      'conditions': ['hearing', 'ears', 'auditory', 'cochlea'],
                      'citation': 'Galambos et al. (1981) PNAS',
                      'waveform': 'sine',
                      'audio_duration': 8},
 '🧠 Sinuses': {'region': 'HEAD',
               'emoji': '🧠',
               'primary_hz': 128.0,
               'primary_source': 'Sound therapy hypothesis',
               'secondary_hz': [174.0, 285.0, 396.0],
               'color': '#8B5CF6',
               'function': 'Cavities that condition inhaled air and contribute to resonance.',
               'therapeutic_note': '128 Hz is a traditional sound-healing association sometimes linked with sinus '
                                   'comfort. No clinical validation is implied. It is displayed as a hypothesis with '
                                   'the appropriate badge.',
               'conditions': ['sinus', 'congestion', 'nasal', 'head pressure'],
               'citation': 'Goldman (2011) Healing Sounds',
               'waveform': 'sine',
               'audio_duration': 8},
 '🧠 Thyroid Gland': {'region': 'NECK',
                     'emoji': '🧠',
                     'primary_hz': 442.0,
                     'primary_source': 'Sound therapy hypothesis',
                     'secondary_hz': [528.0, 396.0, 741.0],
                     'color': '#00BFFF',
                     'function': 'Produces hormones that influence metabolism and energy balance.',
                     'therapeutic_note': '442 Hz is a traditional sound-therapy claim rather than a validated thyroid '
                                         'intervention. The app shows it as a hypothesis only. The badge helps '
                                         'separate it from the stronger evidence categories.',
                     'conditions': ['thyroid', 'metabolism', 'energy', 'fatigue'],
                     'citation': 'Dale (2009) The Subtle Body',
                     'waveform': 'solfeggio',
                     'audio_duration': 8},
 '🧠 Parathyroid Glands': {'region': 'NECK',
                          'emoji': '🧠',
                          'primary_hz': 442.0,
                          'primary_source': 'Sound therapy hypothesis',
                          'secondary_hz': [528.0, 396.0],
                          'color': '#00BFFF',
                          'function': 'Regulate calcium balance through parathyroid hormone.',
                          'therapeutic_note': 'This is a symbolic mapping used in sound-therapy literature. It is not '
                                              'a clinically validated parathyroid treatment. The app labels it clearly '
                                              'as hypothesis.',
                          'conditions': ['calcium', 'parathyroid', 'bone mineral', 'endocrine'],
                          'citation': 'Dale (2009) The Subtle Body',
                          'waveform': 'solfeggio',
                          'audio_duration': 8},
 '🧠 Throat Chakra / Larynx': {'region': 'NECK',
                              'emoji': '🧠',
                              'primary_hz': 741.0,
                              'primary_source': 'Traditional sound-therapy association',
                              'secondary_hz': [528.0, 417.0, 639.0],
                              'color': '#00BFFF',
                              'function': 'Supports speech, airway protection, and vocalization.',
                              'therapeutic_note': '741 Hz is a traditional throat-chakra frequency and is included as '
                                                  'a cultural association. It is not evidence of direct laryngeal '
                                                  'treatment. The badge keeps the claim in the traditional category.',
                              'conditions': ['throat', 'voice', 'larynx', 'speech'],
                              'citation': 'Goldman (2011) Healing Sounds',
                              'waveform': 'solfeggio',
                              'audio_duration': 8},
 '🧠 Cervical Spine': {'region': 'NECK',
                      'emoji': '🧠',
                      'primary_hz': 174.0,
                      'primary_source': 'Sound therapy hypothesis',
                      'secondary_hz': [285.0, 396.0],
                      'color': '#00BFFF',
                      'function': 'Provides structural support and mobility for the neck.',
                      'therapeutic_note': '174 Hz appears in Solfeggio traditions and is often discussed in relation '
                                          'to comfort or relaxation. The app marks it as a hypothesis because clinical '
                                          'validation is lacking. It should not be presented as a cure for spine '
                                          'conditions.',
                      'conditions': ['neck pain', 'cervical', 'posture', 'stiff neck'],
                      'citation': 'Horowitz (2010) Walk on Water',
                      'waveform': 'solfeggio',
                      'audio_duration': 8},
 '🧠 Lymph Nodes (neck)': {'region': 'NECK',
                          'emoji': '🧠',
                          'primary_hz': 285.0,
                          'primary_source': 'Sound therapy hypothesis',
                          'secondary_hz': [396.0, 528.0],
                          'color': '#00BFFF',
                          'function': 'Filter lymph and contribute to immune surveillance.',
                          'therapeutic_note': 'The 285 Hz value is a traditional sound-therapy association. It is '
                                              'included as a hypothesis only. Users can search related immune terms, '
                                              'but the app does not claim a medical effect.',
                          'conditions': ['lymph', 'swollen glands', 'neck swelling', 'immune'],
                          'citation': 'Goldman (2011) Healing Sounds',
                          'waveform': 'solfeggio',
                          'audio_duration': 8},
 '🧠 Heart': {'region': 'CHEST',
             'emoji': '🫀',
             'primary_hz': 0.1,
             'primary_source': 'Experimental research',
             'secondary_hz': [1.0, 0.5, 40.0],
             'color': '#FF4500',
             'function': 'Pumps blood through the circulatory system.',
             'therapeutic_note': '0.1 Hz breathing and resonance work is one of the strongest physiological frequency '
                                 'associations in this app. It relates to heart-rate variability and baroreflex '
                                 'research rather than direct sound healing. The binaural preview is used because the '
                                 'beat is below audible range.',
             'conditions': ['heart', 'hrv', 'cardiac coherence', 'blood pressure'],
             'citation': 'Lehrer & Gevirtz (2014) Front Psychol 5:756',
             'waveform': 'sine',
             'audio_duration': 10},
 '🧠 Heart Chakra': {'region': 'CHEST',
                    'emoji': '🫀',
                    'primary_hz': 639.0,
                    'primary_source': 'Traditional sound-therapy association',
                    'secondary_hz': [528.0, 417.0, 963.0],
                    'color': '#FF4500',
                    'function': 'Symbolic center associated with compassion and interpersonal openness.',
                    'therapeutic_note': '639 Hz is a traditional heart-chakra mapping, not a clinical cardiac '
                                        'frequency. It is shown as a cultural association with explicit evidence '
                                        'grading. The app also lets users explore the research side separately.',
                    'conditions': ['heart chakra', 'compassion', 'connection', 'grief'],
                    'citation': 'Goldman (2011) Healing Sounds',
                    'waveform': 'solfeggio',
                    'audio_duration': 8},
 '🧠 Lungs': {'region': 'CHEST',
             'emoji': '🫁',
             'primary_hz': 1.0,
             'primary_source': 'Experimental research',
             'secondary_hz': [0.1, 2.0, 6.0],
             'color': '#FF4500',
             'function': 'Handle gas exchange and support respiration.',
             'therapeutic_note': 'Slow breathing research shows that respiratory pacing can influence vagal tone and '
                                 'autonomic state. The 1 Hz mapping is used here as a research marker, not as an '
                                 'audible frequency. Binaural playback is used for previewing sub-audible values.',
             'conditions': ['lungs', 'breath', 'respiration', 'asthma'],
             'citation': 'Jerath et al. (2006) Med Hypotheses 67:566-571',
             'waveform': 'sine',
             'audio_duration': 10},
 '🧠 Thymus': {'region': 'CHEST',
              'emoji': '🛡️',
              'primary_hz': 528.0,
              'primary_source': 'Sound therapy hypothesis',
              'secondary_hz': [639.0, 741.0, 963.0],
              'color': '#FF4500',
              'function': 'Supports immune system maturation and T-cell development.',
              'therapeutic_note': '528 Hz is widely discussed in sound-therapy literature, but the mechanism remains '
                                  'hypothetical in this context. The app labels it as a hypothesis so users do not '
                                  'mistake tradition for clinical evidence. This keeps immune claims clearly bounded.',
              'conditions': ['thymus', 'immune', 'immune support', 'recovery'],
              'citation': 'Rein (1988) Frontier Perspect',
              'waveform': 'solfeggio',
              'audio_duration': 8},
 '🧠 Diaphragm': {'region': 'CHEST',
                 'emoji': '🫁',
                 'primary_hz': 1.0,
                 'primary_source': 'Experimental research',
                 'secondary_hz': [0.1, 2.0, 40.0],
                 'color': '#FF4500',
                 'function': 'Primary muscle of inspiration that powers breathing.',
                 'therapeutic_note': 'Diaphragmatic breathing research focuses on autonomic and respiratory '
                                     'physiology, not cure claims. The app uses the experimental badge for this '
                                     'reason. Low frequencies are previewed using binaural beats.',
                 'conditions': ['diaphragm', 'breathing', 'shortness of breath', 'stress'],
                 'citation': 'Jerath et al. (2006) Med Hypotheses',
                 'waveform': 'sine',
                 'audio_duration': 10},
 '🧠 Thoracic Spine': {'region': 'CHEST',
                      'emoji': '🧠',
                      'primary_hz': 174.0,
                      'primary_source': 'Sound therapy hypothesis',
                      'secondary_hz': [285.0, 396.0],
                      'color': '#FF4500',
                      'function': 'Supports rib movement and thoracic posture.',
                      'therapeutic_note': 'This mapping comes from traditional sound-therapy sources. It is a '
                                          'hypothesis and should not be described as clinically validated. The app '
                                          'keeps that distinction visible in the badge.',
                      'conditions': ['thoracic spine', 'mid back', 'posture', 'upper back'],
                      'citation': 'Horowitz (2010) Walk on Water',
                      'waveform': 'solfeggio',
                      'audio_duration': 8},
 '🧠 Ribs / Sternum': {'region': 'CHEST',
                      'emoji': '🧠',
                      'primary_hz': 174.0,
                      'primary_source': 'Sound therapy hypothesis',
                      'secondary_hz': [285.0, 396.0],
                      'color': '#FF4500',
                      'function': 'Protects the thoracic organs and assists breathing mechanics.',
                      'therapeutic_note': '174 Hz is shown as a traditional resonance claim. There is no direct '
                                          'clinical evidence that a tone treats rib or sternum disorders. The evidence '
                                          'badge says this plainly.',
                      'conditions': ['ribs', 'sternum', 'chest wall', 'rib pain'],
                      'citation': 'Horowitz (2010) Walk on Water',
                      'waveform': 'solfeggio',
                      'audio_duration': 8},
 '🧠 Breast Tissue': {'region': 'CHEST',
                     'emoji': '🧠',
                     'primary_hz': 285.0,
                     'primary_source': 'Sound therapy hypothesis',
                     'secondary_hz': [396.0, 528.0],
                     'color': '#FF4500',
                     'function': 'Specialized tissue that supports lactation and tissue structure.',
                     'therapeutic_note': '285 Hz is a traditional sound-healing claim for tissue repair and comfort. '
                                         'The app includes it as a hypothesis only. It is not a medical '
                                         'recommendation.',
                     'conditions': ['breast tissue', 'breast pain', 'mammary', 'lactation'],
                     'citation': 'Goldman (2011) Healing Sounds',
                     'waveform': 'solfeggio',
                     'audio_duration': 8},
 '🧠 Liver': {'region': 'ABDOMEN',
             'emoji': '🟢',
             'primary_hz': 317.0,
             'primary_source': 'Sound therapy hypothesis',
             'secondary_hz': [528.0, 396.0, 741.0],
             'color': '#00FF7F',
             'function': 'Metabolizes nutrients, detoxifies compounds, and stores energy.',
             'therapeutic_note': '317 Hz is included as a liver resonance claim from sound-therapy literature. It is '
                                 'not a clinically established liver treatment. The evidence label keeps the '
                                 'distinction clear.',
             'conditions': ['liver', 'detox', 'hepatitis', 'fatigue'],
             'citation': 'Dale (2009) The Subtle Body',
             'waveform': 'solfeggio',
             'audio_duration': 8},
 '🧠 Gallbladder': {'region': 'ABDOMEN',
                   'emoji': '🟢',
                   'primary_hz': 317.0,
                   'primary_source': 'Sound therapy hypothesis',
                   'secondary_hz': [528.0, 396.0],
                   'color': '#00FF7F',
                   'function': 'Stores and concentrates bile for fat digestion.',
                   'therapeutic_note': 'This is a symbolic frequency mapping rather than a validated gallbladder '
                                       'therapy. It remains in the hypothesis category. Search results in the app help '
                                       'tie the research context to related symptoms.',
                   'conditions': ['gallbladder', 'bile', 'digestive pain', 'gallstones'],
                   'citation': 'Dale (2009) The Subtle Body',
                   'waveform': 'solfeggio',
                   'audio_duration': 8},
 '🧠 Stomach': {'region': 'ABDOMEN',
               'emoji': '🟢',
               'primary_hz': 237.0,
               'primary_source': 'Sound therapy hypothesis',
               'secondary_hz': [285.0, 396.0],
               'color': '#00FF7F',
               'function': 'Begins mechanical and chemical digestion of food.',
               'therapeutic_note': '237 Hz appears in traditional sound-therapy material with no strong clinical '
                                   'validation. It is shown as a hypothesis and not a therapeutic prescription. The '
                                   'app allows exploration without overstating certainty.',
               'conditions': ['stomach', 'nausea', 'indigestion', 'acid reflux'],
               'citation': 'Dale (2009) The Subtle Body',
               'waveform': 'solfeggio',
               'audio_duration': 8},
 '🧠 Pancreas': {'region': 'ABDOMEN',
                'emoji': '🟢',
                'primary_hz': 329.0,
                'primary_source': 'Sound therapy hypothesis',
                'secondary_hz': [285.0, 396.0],
                'color': '#00FF7F',
                'function': 'Produces digestive enzymes and helps regulate glucose.',
                'therapeutic_note': '329 Hz is a proposed resonance frequency with no established pancreatic clinical '
                                    'evidence. The label remains hypothesis. This keeps the app aligned with '
                                    'scientific caution.',
                'conditions': ['pancreas', 'blood sugar', 'glucose', 'digestion'],
                'citation': 'Dale (2009) The Subtle Body',
                'waveform': 'solfeggio',
                'audio_duration': 8},
 '🧠 Spleen': {'region': 'ABDOMEN',
              'emoji': '🟢',
              'primary_hz': 281.0,
              'primary_source': 'Sound therapy hypothesis',
              'secondary_hz': [285.0, 528.0],
              'color': '#00FF7F',
              'function': 'Filters blood and supports immune-related functions.',
              'therapeutic_note': '281 Hz is a speculative resonance mapping. It has no peer-reviewed validation as a '
                                  'spleen treatment. The app shows that clearly in the evidence label.',
              'conditions': ['spleen', 'immune', 'blood filtering', 'fatigue'],
              'citation': 'Dale (2009) The Subtle Body',
              'waveform': 'solfeggio',
              'audio_duration': 8},
 '🧠 Small Intestine': {'region': 'ABDOMEN',
                       'emoji': '🟢',
                       'primary_hz': 281.0,
                       'primary_source': 'Sound therapy hypothesis',
                       'secondary_hz': [285.0, 396.0],
                       'color': '#00FF7F',
                       'function': 'Completes nutrient absorption and digestive processing.',
                       'therapeutic_note': 'The frequency is included as a traditional resonance claim rather than a '
                                           'validated digestive treatment. It is useful for research browsing, not '
                                           'clinical decision-making. The app keeps that boundary visible.',
                       'conditions': ['small intestine', 'digestion', 'absorption', 'gut'],
                       'citation': 'Dale (2009) The Subtle Body',
                       'waveform': 'solfeggio',
                       'audio_duration': 8},
 '🧠 Large Intestine / Colon': {'region': 'ABDOMEN',
                               'emoji': '🟢',
                               'primary_hz': 176.0,
                               'primary_source': 'Sound therapy hypothesis',
                               'secondary_hz': [285.0, 396.0],
                               'color': '#00FF7F',
                               'function': 'Absorbs water and helps form stool.',
                               'therapeutic_note': '176 Hz is a traditional sound-therapy association for the colon. '
                                                   'It is shown as a hypothesis only, not a medical treatment. The '
                                                   'research view remains separated from the historical claim.',
                               'conditions': ['colon', 'large intestine', 'constipation', 'gut health'],
                               'citation': 'Dale (2009) The Subtle Body',
                               'waveform': 'solfeggio',
                               'audio_duration': 8},
 '🧠 Kidneys': {'region': 'ABDOMEN',
               'emoji': '🟢',
               'primary_hz': 319.0,
               'primary_source': 'Sound therapy hypothesis',
               'secondary_hz': [528.0, 396.0],
               'color': '#00FF7F',
               'function': 'Filter blood, balance fluids, and regulate electrolytes.',
               'therapeutic_note': '319 Hz is a theoretical resonance claim without peer-reviewed validation for '
                                   'kidney treatment. The app labels it as hypothesis to prevent overstatement. Users '
                                   'can still explore the connection to related conditions.',
               'conditions': ['kidneys', 'renal', 'fluid balance', 'kidney stones'],
               'citation': 'Dale (2009) The Subtle Body',
               'waveform': 'solfeggio',
               'audio_duration': 8},
 '🧠 Adrenal Glands': {'region': 'ABDOMEN',
                      'emoji': '🟢',
                      'primary_hz': 492.0,
                      'primary_source': 'Sound therapy hypothesis',
                      'secondary_hz': [528.0, 639.0],
                      'color': '#00FF7F',
                      'function': 'Produce stress-response hormones such as cortisol and adrenaline.',
                      'therapeutic_note': '492 Hz is a traditional mapping in sound-therapy sources, not a validated '
                                          'adrenal intervention. The evidence grade keeps the claim in the hypothesis '
                                          'tier. It is safe research browsing, not treatment advice.',
                      'conditions': ['adrenal', 'stress', 'cortisol', 'hpa axis'],
                      'citation': 'Dale (2009) The Subtle Body',
                      'waveform': 'solfeggio',
                      'audio_duration': 8},
 '🧠 Lumbar Spine': {'region': 'ABDOMEN',
                    'emoji': '🧠',
                    'primary_hz': 174.0,
                    'primary_source': 'Sound therapy hypothesis',
                    'secondary_hz': [285.0, 396.0],
                    'color': '#00FF7F',
                    'function': 'Supports the lower back and transmits loads between trunk and pelvis.',
                    'therapeutic_note': 'Lumbar resonance claims are traditional and should not be interpreted as '
                                        'evidence-based analgesia. The frequency is marked as hypothesis. The app '
                                        'encourages careful interpretation.',
                    'conditions': ['lower back', 'lumbar', 'back pain', 'posture'],
                    'citation': 'Horowitz (2010) Walk on Water',
                    'waveform': 'solfeggio',
                    'audio_duration': 8},
 '🧠 Bladder': {'region': 'PELVIS',
               'emoji': '🟠',
               'primary_hz': 352.0,
               'primary_source': 'Sound therapy hypothesis',
               'secondary_hz': [396.0, 417.0],
               'color': '#FFD700',
               'function': 'Stores urine before elimination.',
               'therapeutic_note': '352 Hz is a traditional sound-therapy value for the bladder. It has no established '
                                   'clinical validation. The app labels it accordingly so the result is not '
                                   'overinterpreted.',
               'conditions': ['bladder', 'urinary', 'urgency', 'incontinence'],
               'citation': 'Dale (2009) The Subtle Body',
               'waveform': 'solfeggio',
               'audio_duration': 8},
 '🧠 Reproductive Organs': {'region': 'PELVIS',
                           'emoji': '🟠',
                           'primary_hz': 285.0,
                           'primary_source': 'Sound therapy hypothesis',
                           'secondary_hz': [396.0, 417.0],
                           'color': '#FFD700',
                           'function': 'Support reproduction and hormonal signaling.',
                           'therapeutic_note': '285 Hz is included as a body-frequency tradition without direct '
                                               'clinical proof for reproductive organs. The app keeps the claim in the '
                                               'hypothesis band. It is for research exploration only.',
                           'conditions': ['reproductive', 'fertility', 'pelvis', 'hormonal'],
                           'citation': 'Goldman (2011) Healing Sounds',
                           'waveform': 'solfeggio',
                           'audio_duration': 8},
 '🧠 Sacral Chakra / Pelvis': {'region': 'PELVIS',
                              'emoji': '🧡',
                              'primary_hz': 417.0,
                              'primary_source': 'Traditional sound-therapy association',
                              'secondary_hz': [396.0, 528.0],
                              'color': '#FFD700',
                              'function': 'Symbolic center associated with creativity and pelvic vitality.',
                              'therapeutic_note': '417 Hz is a traditional sacral-chakra frequency. It is not a '
                                                  'medical claim. The label marks it as a traditional association and '
                                                  'nothing more.',
                              'conditions': ['sacral chakra', 'pelvis', 'creativity', 'emotions'],
                              'citation': 'Horowitz (2010) Walk on Water',
                              'waveform': 'solfeggio',
                              'audio_duration': 8},
 '🧠 Root Chakra / Perineum': {'region': 'PELVIS',
                              'emoji': '🧡',
                              'primary_hz': 396.0,
                              'primary_source': 'Traditional sound-therapy association',
                              'secondary_hz': [417.0, 528.0],
                              'color': '#FFD700',
                              'function': 'Symbolic grounding center associated with stability and safety.',
                              'therapeutic_note': '396 Hz is a traditional root-chakra frequency. It is presented as '
                                                  'cultural association only. No medical claim is made in the app.',
                              'conditions': ['root chakra', 'perineum', 'grounding', 'fear'],
                              'citation': 'Horowitz (2010) Walk on Water',
                              'waveform': 'solfeggio',
                              'audio_duration': 8},
 '🧠 Sciatic Nerve': {'region': 'PELVIS',
                     'emoji': '🧡',
                     'primary_hz': 174.0,
                     'primary_source': 'Sound therapy hypothesis',
                     'secondary_hz': [285.0, 396.0],
                     'color': '#FFD700',
                     'function': 'Major peripheral nerve serving the lower limb.',
                     'therapeutic_note': 'Sciatic resonance is a traditional idea and should not be read as a '
                                         'validated neuropathy treatment. The evidence grade keeps it in the '
                                         'hypothesis range. It is a guide for research browsing only.',
                     'conditions': ['sciatica', 'sciatic nerve', 'leg pain', 'nerve pain'],
                     'citation': 'Goldman (2011) Healing Sounds',
                     'waveform': 'solfeggio',
                     'audio_duration': 8},
 '🧠 Hips / Pelvis Bones': {'region': 'PELVIS',
                           'emoji': '🧡',
                           'primary_hz': 174.0,
                           'primary_source': 'Sound therapy hypothesis',
                           'secondary_hz': [285.0, 396.0],
                           'color': '#FFD700',
                           'function': 'Support locomotion and transfer force between trunk and legs.',
                           'therapeutic_note': '174 Hz is used here as a traditional resonance value for skeletal '
                                               'comfort. There is no direct clinical proof that the tone heals hips or '
                                               'bones. The app keeps the distinction explicit.',
                           'conditions': ['hips', 'pelvis bones', 'hip pain', 'mobility'],
                           'citation': 'Horowitz (2010) Walk on Water',
                           'waveform': 'solfeggio',
                           'audio_duration': 8},
 '🧠 Muscles (all)': {'region': 'LIMBS',
                     'emoji': '💪',
                     'primary_hz': 285.0,
                     'primary_source': 'Sound therapy hypothesis',
                     'secondary_hz': [174.0, 396.0],
                     'color': '#4169E1',
                     'function': 'Generate force for movement and posture control.',
                     'therapeutic_note': '285 Hz appears in many sound-therapy sources for tissue support. It remains '
                                         'a hypothesis rather than a validated therapy for muscle repair. The app '
                                         'shows that clearly.',
                     'conditions': ['muscle', 'muscles', 'soreness', 'recovery'],
                     'citation': 'Goldman (2011) Healing Sounds',
                     'waveform': 'solfeggio',
                     'audio_duration': 8},
 '🧠 Bones / Skeleton': {'region': 'LIMBS',
                        'emoji': '🦴',
                        'primary_hz': 174.0,
                        'primary_source': 'Sound therapy hypothesis',
                        'secondary_hz': [285.0, 396.0],
                        'color': '#4169E1',
                        'function': 'Provide structural support, leverage, and mineral storage.',
                        'therapeutic_note': '174 Hz is a traditional sound-therapy value. It is distinct from clinical '
                                            'bone-healing ultrasound research, which uses a very different physical '
                                            'mechanism. The app labels this as hypothesis to avoid conflation.',
                        'conditions': ['bones', 'fracture', 'skeleton', 'osteoporosis'],
                        'citation': 'Kristiansen et al. (1997) J Bone Joint Surg',
                        'waveform': 'solfeggio',
                        'audio_duration': 8},
 '🧠 Joints / Cartilage': {'region': 'LIMBS',
                          'emoji': '🦴',
                          'primary_hz': 285.0,
                          'primary_source': 'Sound therapy hypothesis',
                          'secondary_hz': [174.0, 396.0],
                          'color': '#4169E1',
                          'function': 'Enable articulation and cushion movement between bones.',
                          'therapeutic_note': 'The 285 Hz value is a hypothesis associated with tissue repair. It is '
                                              'not a validated cartilage therapy. The app keeps the evidence grade '
                                              'visible at all times.',
                          'conditions': ['joints', 'cartilage', 'arthritis', 'mobility'],
                          'citation': 'Goldman (2011) Healing Sounds',
                          'waveform': 'solfeggio',
                          'audio_duration': 8},
 '🧠 Tendons / Ligaments': {'region': 'LIMBS',
                           'emoji': '🪢',
                           'primary_hz': 285.0,
                           'primary_source': 'Sound therapy hypothesis',
                           'secondary_hz': [174.0, 396.0],
                           'color': '#4169E1',
                           'function': 'Connect muscles to bones and stabilize joints.',
                           'therapeutic_note': 'This is a traditional resonance claim and not a proven tendon therapy. '
                                               'It remains in the hypothesis category. The app exposes that limitation '
                                               'directly.',
                           'conditions': ['tendon', 'ligament', 'sprain', 'strain'],
                           'citation': 'Ebenbichler et al. (1998) Lancet',
                           'waveform': 'solfeggio',
                           'audio_duration': 8},
 '🧠 Peripheral Nerves': {'region': 'LIMBS',
                         'emoji': '🧠',
                         'primary_hz': 174.0,
                         'primary_source': 'Sound therapy hypothesis',
                         'secondary_hz': [285.0, 396.0],
                         'color': '#4169E1',
                         'function': 'Transmit signals between the central nervous system and the body.',
                         'therapeutic_note': 'Peripheral nerve resonance is a speculative mapping. It does not replace '
                                             'neurological care or rehabilitation. The evidence badge marks it '
                                             'accordingly.',
                         'conditions': ['nerve', 'neuropathy', 'tingling', 'peripheral nerve'],
                         'citation': 'Horowitz (2010) Walk on Water',
                         'waveform': 'solfeggio',
                         'audio_duration': 8},
 '🧠 Skin / Fascia': {'region': 'LIMBS',
                     'emoji': '🧴',
                     'primary_hz': 285.0,
                     'primary_source': 'Sound therapy hypothesis',
                     'secondary_hz': [174.0, 396.0],
                     'color': '#4169E1',
                     'function': 'Protect the body and provide sensory and connective support.',
                     'therapeutic_note': 'Skin and fascia are mapped here using a sound-therapy hypothesis. There is '
                                         'no direct clinical evidence for a skin-healing frequency in this sense. The '
                                         'app avoids overstating certainty.',
                     'conditions': ['skin', 'fascia', 'wound', 'connective tissue'],
                     'citation': 'Goldman (2011) Healing Sounds',
                     'waveform': 'solfeggio',
                     'audio_duration': 8},
 '🧠 Lymphatic System': {'region': 'LIMBS',
                        'emoji': '🧴',
                        'primary_hz': 285.0,
                        'primary_source': 'Sound therapy hypothesis',
                        'secondary_hz': [528.0, 396.0],
                        'color': '#4169E1',
                        'function': 'Returns tissue fluid to circulation and supports immune transport.',
                        'therapeutic_note': 'The lymphatic system mapping comes from traditional sound-therapy '
                                            'sources. It is a hypothesis only. Users should not confuse it with '
                                            'medical treatment for edema or lymph disorders.',
                        'conditions': ['lymphatic', 'lymph', 'detox', 'swelling'],
                        'citation': 'Goldman (2011) Healing Sounds',
                        'waveform': 'solfeggio',
                        'audio_duration': 8},
 '🧠 Circulatory System': {'region': 'SYSTEMIC',
                          'emoji': '🩸',
                          'primary_hz': 0.1,
                          'primary_source': 'Experimental research',
                          'secondary_hz': [1.0, 40.0, 10.0],
                          'color': '#FF00FF',
                          'function': 'Moves blood and distributes oxygen, nutrients, and heat.',
                          'therapeutic_note': 'Circulatory resonance is most often discussed in relation to heart-rate '
                                              'variability and slow breathing. That makes it experimentally grounded '
                                              'but not a direct organ cure. For sub-audible playback, the app switches '
                                              'to binaural beats.',
                          'conditions': ['circulation', 'blood flow', 'hrv', 'blood pressure'],
                          'citation': 'Lehrer & Gevirtz (2014) Front Psychol',
                          'waveform': 'sine',
                          'audio_duration': 10},
 '🧠 Immune System': {'region': 'SYSTEMIC',
                     'emoji': '🛡️',
                     'primary_hz': 528.0,
                     'primary_source': 'Sound therapy hypothesis',
                     'secondary_hz': [639.0, 741.0, 963.0],
                     'color': '#FF00FF',
                     'function': 'Defends the body against pathogens and abnormal cells.',
                     'therapeutic_note': '528 Hz is commonly discussed in sound-therapy and wellness contexts, but the '
                                         'claim remains a hypothesis. The app explicitly labels it that way. It is '
                                         'safe educational browsing, not treatment.',
                     'conditions': ['immune', 'immunity', 'infection', 'recovery'],
                     'citation': 'Bittman et al. (2001) Altern Ther Health Med',
                     'waveform': 'solfeggio',
                     'audio_duration': 8},
 '🧠 Endocrine System': {'region': 'SYSTEMIC',
                        'emoji': '🧪',
                        'primary_hz': 317.0,
                        'primary_source': 'Sound therapy hypothesis',
                        'secondary_hz': [442.0, 492.0, 528.0],
                        'color': '#FF00FF',
                        'function': 'Coordinates hormones that regulate metabolism, stress, and growth.',
                        'therapeutic_note': 'This is a broad resonance mapping from sound-therapy literature rather '
                                            'than a clinical endocrine intervention. The app keeps it in the '
                                            'hypothesis category. That distinction is important for responsible use.',
                        'conditions': ['endocrine', 'hormones', 'metabolism', 'stress'],
                        'citation': 'Dale (2009) The Subtle Body',
                        'waveform': 'solfeggio',
                        'audio_duration': 8},
 '🧠 Nervous System (central)': {'region': 'SYSTEMIC',
                                'emoji': '🧠',
                                'primary_hz': 40.0,
                                'primary_source': 'Experimental research',
                                'secondary_hz': [10.0, 6.0, 2.0],
                                'color': '#FF00FF',
                                'function': 'Integrates sensation, movement, memory, and cognition.',
                                'therapeutic_note': 'Central nervous system entrainment at gamma frequencies is among '
                                                    'the most studied entries in this app. The mapping is presented as '
                                                    'research, not as a cure. Human translation remains an open area '
                                                    'of study.',
                                'conditions': ['nervous system', 'cns', 'brain', 'neurology'],
                                'citation': 'Iaccarino et al. (2016) Nature',
                                'waveform': 'sine',
                                'audio_duration': 8}}

REGION_ORDER = ["HEAD", "NECK", "CHEST", "ABDOMEN", "PELVIS", "LIMBS", "SYSTEMIC"]
REGION_STYLES = {
    "HEAD": "#8B5CF6",
    "NECK": "#00BFFF",
    "CHEST": "#FF4500",
    "ABDOMEN": "#00FF7F",
    "PELVIS": "#FFD700",
    "LIMBS": "#4169E1",
    "SYSTEMIC": "#FF00FF",
}


def organ_display_name(organ_key: str) -> str:
    return organ_key.split(" ", 1)[1] if " " in organ_key else organ_key


def organ_slug(organ_key: str) -> str:
    keep = []
    for ch in organ_key.lower():
        if ch.isalnum():
            keep.append(ch)
        elif keep and keep[-1] != "_":
            keep.append("_")
    slug = "".join(keep).strip("_")
    return slug or "organ"


def evidence_badge(label: str) -> str:
    color = EVIDENCE_COLORS.get(label, "#AAAAAA")
    icon = EVIDENCE_ICONS.get(label, "📎")
    return f'<span class="badge" style="background:{color}22;color:{color};border-color:{color}55;">{icon} {label}</span>'


def evidence_label_from_source(source: str) -> str:
    return source


def build_sidebar(all_organs: List[str]) -> Tuple[str, str]:
    render_sidebar_header()
    search_q = st.sidebar.text_input(
        "🔍 Search organs or conditions...",
        key="body_search",
        placeholder="heart, anxiety, liver, sleep...",
    )

    query = search_q.strip().lower()
    display_organs = []
    for organ_key, data in BODY_ORGAN_DB.items():
        haystack = " ".join([organ_key, data.get("function", ""), data.get("therapeutic_note", ""), " ".join(data.get("conditions", []))]).lower()
        if query and query not in haystack:
            continue
        display_organs.append(organ_key)

    if not display_organs:
        display_organs = all_organs

    prev_region = None
    for organ_key in display_organs:
        region = BODY_ORGAN_DB[organ_key]["region"]
        if region != prev_region:
            st.sidebar.markdown(f'<div class="section-label" style="padding:2px 12px;">{region}</div>', unsafe_allow_html=True)
            prev_region = region

    if st.session_state.get("selected_organ") not in display_organs:
        st.session_state["selected_organ"] = display_organs[0]

    sel_idx = display_organs.index(st.session_state["selected_organ"])
    selected_organ = st.sidebar.radio("", display_organs, index=sel_idx, label_visibility="collapsed")
    st.session_state["selected_organ"] = selected_organ
    return selected_organ, search_q


def render_organ_card(organ_key: str, data: Dict) -> None:
    color = data["color"]
    primary = data["primary_hz"]
    ev = data["primary_source"]
    sec_pills = " ".join(
        [
            f'<span class="pill" style="background:{color}18;color:{color};border:1px solid {color}55;">{hz:g} Hz</span>'
            for hz in data.get("secondary_hz", [])
        ]
    )
    st.markdown(
        f"""
        <div class="freq-card" style="border-left:4px solid {color}; text-align:center;">
            <div style="font-size:4rem;line-height:1.0;">{data["emoji"]}</div>
            <div style="font-family:Orbitron,sans-serif;font-size:1.02rem;color:{color};margin:0.2rem 0 0.35rem;">{organ_display_name(organ_key)}</div>
            <div class="mono" style="font-size:2.7rem;color:{color};line-height:1;">{primary:g}</div>
            <div style="font-size:0.74rem;color:{color};letter-spacing:0.15em;margin-top:0.1rem;">HZ PRIMARY</div>
            <div style="margin:0.75rem 0 0.35rem;">{sec_pills}</div>
            <div style="font-size:0.86rem;color:#aeb5d6;margin-top:0.55rem;">{data["function"]}</div>
            <div style="font-size:0.92rem;color:#d6dcff;line-height:1.7;text-align:left;margin-top:0.8rem;">{data["therapeutic_note"]}</div>
            <div style="margin-top:0.8rem;">{evidence_badge(ev)}</div>
            <div style="font-family:'Share Tech Mono', monospace;font-size:0.72rem;color:#8f98c7;margin-top:0.6rem;">📖 {data["citation"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Select a secondary frequency")
    cols = st.columns(min(4, max(1, len(data.get("secondary_hz", [])))))
    for idx, hz in enumerate(data.get("secondary_hz", [])):
        with cols[idx % len(cols)]:
            if st.button(f"{hz:g} Hz", key=f"sec_{organ_slug(organ_key)}_{hz}"):
                st.session_state[f"selected_freq_{organ_slug(organ_key)}"] = float(hz)
                st.session_state["selected_organ"] = organ_key
                st.rerun()


def make_audio(primary_hz: float, waveform: str, duration: int, use_binaural: bool, force_binaural: bool = False):
    if force_binaural or (use_binaural and primary_hz < 100):
        return apply_fade(generate_binaural_beat(200.0, primary_hz, duration)), True
    if waveform == "solfeggio" and primary_hz >= 100:
        return apply_fade(generate_solfeggio_tone(primary_hz, duration)), False
    return apply_fade(generate_sine_wave(primary_hz, duration)), False


def render_audio_controls(organ_key: str, data: Dict) -> None:
    st.markdown("### 🔊 Generate Therapeutic Tone")
    selected_default = st.session_state.get(f"selected_freq_{organ_slug(organ_key)}", data["primary_hz"])
    freq_options = [data["primary_hz"]] + [hz for hz in data.get("secondary_hz", []) if hz != data["primary_hz"]]
    try:
        default_idx = freq_options.index(selected_default)
    except ValueError:
        default_idx = 0
    freq_to_play = st.selectbox(
        "Frequency",
        options=freq_options,
        index=default_idx,
        format_func=lambda x: f"{x:g} Hz",
        key=f"freq_sel_{organ_slug(organ_key)}",
    )
    dur = st.slider("Duration (seconds)", 3, 30, int(data["audio_duration"]), key=f"dur_{organ_slug(organ_key)}")
    force_binaural = freq_to_play < 20
    use_binaural = force_binaural or (freq_to_play < 100 and st.checkbox("🎧 Binaural beat (headphones)", key=f"bin_{organ_slug(organ_key)}"))
    if force_binaural:
        st.info("This frequency is below the audible range, so playback uses a binaural carrier tone.")
    if st.button("▶ Generate Audio", key=f"gen_{organ_slug(organ_key)}"):
        with st.spinner("Synthesising..."):
            try:
                audio, stereo_flag = make_audio(float(freq_to_play), data["waveform"], int(dur), bool(use_binaural), force_binaural=force_binaural)
                wav = audio_to_wav_bytes(audio, stereo=stereo_flag)
                st.audio(wav, format="audio/wav")
                st.download_button(
                    "⬇ Download WAV",
                    wav,
                    file_name=f"{organ_slug(organ_key)}_{float(freq_to_play):.0f}hz_{data['waveform']}.wav",
                    mime="audio/wav",
                    key=f"dl_{organ_slug(organ_key)}",
                )
            except Exception as exc:
                st.error(f"Audio error: {exc}. Please ensure the required scientific Python packages are installed.")


def render_research_tab(organ_key: str, data: Dict) -> None:
    st.markdown(
        f"**{organ_display_name(organ_key)}** is mapped to **{data['primary_hz']:g} Hz** as **{data['primary_source']}**.",
    )
    st.markdown(f"**Primary citation:** `{data['citation']}`")
    with st.expander("Secondary Frequencies", expanded=True):
        for hz in data.get("secondary_hz", []):
            st.markdown(f"- `{hz:g} Hz` — secondary research or traditional comparison frequency.")
    st.markdown("#### Mechanism Hypothesis")
    bullets = [
        "Frequency may influence attention, relaxation, or autonomic state through rhythmic sensory stimulation.",
        "The strongest evidence in this app is shown with the experimental and brainwave-entrainment badges.",
        "Traditional Solfeggio values are displayed for reference only and are not equivalent to clinical proof.",
        "For frequencies below 20 Hz, the audio preview uses a binaural carrier because the target beat is inaudible.",
    ]
    for item in bullets:
        st.markdown(f"- {item}")
    st.warning("Clinical caution: this app is educational only and does not provide medical treatment, diagnosis, or advice.")


def render_related_conditions_tab(organ_key: str, data: Dict, df_global: pd.DataFrame) -> None:
    st.markdown("#### Related Conditions")
    st.markdown(f"**{len(data.get('conditions', []))} conditions researched for this organ**")
    matches = []
    for cond in data.get("conditions", []):
        q = cond.lower().strip()
        if not q:
            continue
        subset = df_global[
            df_global["condition"].str.lower().str.contains(q, na=False)
            | df_global["category"].str.lower().str.contains(q, na=False)
            | df_global["organ"].str.lower().str.contains(organ_display_name(organ_key).lower(), na=False)
        ].copy()
        if not subset.empty:
            subset["_order"] = subset["evidence_type"].map({
                "Experimental research": 0,
                "Brainwave entrainment research": 1,
                "Sound therapy hypothesis": 2,
                "Traditional sound-therapy association": 3,
            }).fillna(99)
            matches.append(subset)

    if not matches:
        st.info("No direct CSV matches found for the organ-specific conditions in the current database.")
        return

    combined = pd.concat(matches, ignore_index=True).drop_duplicates(subset=["condition", "frequency_hz", "citation_source"]).sort_values(
        by=["_order", "condition"], ascending=[True, True]
    )
    for i, row in combined.iterrows():
        hz = float(row["frequency_hz"])
        evidence = row["evidence_type"]
        color = EVIDENCE_COLORS.get(evidence, "#AAAAAA")
        icon = EVIDENCE_ICONS.get(evidence, "📎")
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"**{row['condition']}**")
                st.markdown(f"`{hz:g} Hz`  {evidence_badge(evidence)}", unsafe_allow_html=True)
                st.caption(str(row.get("mechanism_hypothesis", "")))
                st.code(str(row.get("citation_source", "")), language=None)
            with c2:
                if st.button(f"🫀 Jump to {organ_display_name(organ_key)}", key=f"jump_{organ_slug(organ_key)}_{i}"):
                    st.session_state["selected_organ"] = organ_key
                    st.rerun()
                if st.button(f"▶ Play {hz:g} Hz", key=f"play_{organ_slug(organ_key)}_{i}"):
                    try:
                        aud = apply_fade(generate_sine_wave(hz if hz > 0 else 1.0, 6))
                        st.audio(audio_to_wav_bytes(aud), format="audio/wav")
                    except Exception as exc:
                        st.error(f"Could not generate audio: {exc}")

    st.markdown("[View all in Disease Database →](#)")


def render_similar_tab(organ_key: str, data: Dict, df_global: pd.DataFrame) -> None:
    primary = float(data["primary_hz"])
    nearby = df_global.copy()
    nearby["distance"] = (nearby["frequency_hz"].astype(float) - primary).abs()
    nearby = nearby.sort_values(["distance", "condition"]).head(8)
    st.markdown("#### Similar Frequencies")
    for _, row in nearby.iterrows():
        st.markdown(
            f"- **{row['condition']}** — `{row['frequency_hz']:g} Hz` {evidence_badge(str(row['evidence_type']))}",
            unsafe_allow_html=True,
        )
    st.caption("These are nearby values from the CSV, not proof of therapeutic equivalence.")


def render_region_chart(current_region: str) -> None:
    df = pd.DataFrame(
        [
            {"organ": k, "frequency_hz": v["primary_hz"], "evidence_type": v["primary_source"]}
            for k, v in BODY_ORGAN_DB.items()
            if v["region"] == current_region
        ]
    )
    fig = make_frequency_bar_chart(df, title=f"{current_region} Region Frequency Map")
    st.plotly_chart(fig, use_container_width=True)


def render_search_results(search_q: str, df_global: pd.DataFrame) -> None:
    q = (search_q or "").strip()
    if len(q) < 2:
        return

    organ_matches = []
    for organ_key, data in BODY_ORGAN_DB.items():
        haystack = " ".join([organ_key, data.get("function", ""), data.get("therapeutic_note", ""), " ".join(data.get("conditions", []))]).lower()
        if q.lower() in haystack:
            organ_matches.append(
                {
                    "condition": organ_display_name(organ_key),
                    "organ": organ_key,
                    "frequency_hz": float(data["primary_hz"]),
                    "evidence_type": data["primary_source"],
                    "mechanism_hypothesis": data["therapeutic_note"][:220],
                    "research_summary": data["therapeutic_note"][:260],
                    "citation_source": data["citation"],
                    "waveform": data["waveform"],
                }
            )

    csv_hits = search_frequencies(q, df_global)
    if not csv_hits.empty:
        csv_hits = csv_hits.assign(organ=csv_hits["organ"].fillna(""))
        csv_hits = csv_hits[["condition", "organ", "frequency_hz", "evidence_type", "mechanism_hypothesis", "research_summary", "citation_source"]]
    if organ_matches:
        organ_df = pd.DataFrame(organ_matches)
    else:
        organ_df = pd.DataFrame(columns=["condition", "organ", "frequency_hz", "evidence_type", "mechanism_hypothesis", "research_summary", "citation_source"])

    combined = pd.concat([csv_hits, organ_df], ignore_index=True, sort=False) if not csv_hits.empty or not organ_df.empty else pd.DataFrame()
    if combined.empty:
        st.info("No results. Try: anxiety, sleep, pain, heart, liver.")
        return

    combined = combined.drop_duplicates(subset=["condition", "organ", "frequency_hz"]).copy()
    combined["_rank"] = combined["evidence_type"].map({
        "Experimental research": 0,
        "Brainwave entrainment research": 1,
        "Sound therapy hypothesis": 2,
        "Traditional sound-therapy association": 3,
    }).fillna(99)
    combined = combined.sort_values(["_rank", "condition"]).reset_index(drop=True)

    st.markdown(f"### Found {len(combined)} results across {combined['organ'].nunique()} organs")
    for i, row in combined.iterrows():
        hz = float(row["frequency_hz"])
        evidence = str(row.get("evidence_type", ""))
        organ = str(row.get("organ", ""))
        with st.container(border=True):
            st.markdown(f"**{row['condition']}** — {organ if organ else 'CSV match'}")
            st.markdown(f"`{hz:g} Hz`  {evidence_badge(evidence)}", unsafe_allow_html=True)
            st.caption(str(row.get("mechanism_hypothesis") or row.get("research_summary") or ""))
            st.code(str(row.get("citation_source", "")), language=None)
            c1, c2 = st.columns([1, 1])
            with c1:
                if organ and organ in BODY_ORGAN_DB:
                    if st.button(f"🫀 Jump to {organ_display_name(organ)}", key=f"search_jump_{i}"):
                        st.session_state["selected_organ"] = organ
                        st.rerun()
            with c2:
                if st.button(f"▶ Play {hz:g} Hz", key=f"search_play_{i}"):
                    try:
                        aud = apply_fade(generate_sine_wave(hz if hz > 0 else 1.0, 6))
                        st.audio(audio_to_wav_bytes(aud), format="audio/wav")
                    except Exception as exc:
                        st.error(f"Could not generate audio: {exc}")


def main() -> None:
    df_global = get_data()
    all_organs = list(BODY_ORGAN_DB.keys())
    selected_organ, search_q = build_sidebar(all_organs)
    data = BODY_ORGAN_DB[selected_organ]
    current_region = data["region"]

    st.markdown(
        f'<div class="hero-title">{data["emoji"]} {organ_display_name(selected_organ)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="hero-subtitle">Region: <strong>{current_region}</strong> · Primary frequency: <span class="mono">{data["primary_hz"]:g} Hz</span> · Evidence: {data["primary_source"]}</div>',
        unsafe_allow_html=True,
    )
    render_disclaimer()

    left, right = st.columns([1.2, 2.8], gap="large")
    with left:
        render_organ_card(selected_organ, data)
        render_audio_controls(selected_organ, data)
    with right:
        tab1, tab2, tab3 = st.tabs(["Research Evidence", "Related Conditions", "Similar Frequencies"])
        with tab1:
            render_research_tab(selected_organ, data)
        with tab2:
            render_related_conditions_tab(selected_organ, data, df_global)
        with tab3:
            render_similar_tab(selected_organ, data, df_global)

    st.markdown("### Frequency Chart")
    render_region_chart(current_region)

    st.markdown("### Disease & Symptom Search")
    st.text_input(
        "Type a disease, symptom, or organ — e.g. anxiety, liver pain, insomnia, PTSD...",
        key="global_search_input",
        placeholder="anxiety, sleep, pain, heart, liver...",
    )
    render_search_results(st.session_state.get("global_search_input", search_q), df_global)


if __name__ == "__main__":
    main()
