#!/usr/bin/env python3
"""Part P step 2: the 320 paraphrases (80 sources x 4 operators from para/sources.jsonl), written by Claude
2026-11-16 before any typing run. Rules: meaning unchanged (same compiled test as the source claim); every quantity
keeps its identity (region, tracer, measure); only the wording targeted by the operator changes. Writes
para/paraphrases.jsonl and prints lexical-overlap summaries (token Jaccard with the source)."""
import json
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = "(more negative annual change in MMSE)"
B = "(larger annual decline in MMSE)"
P = {
 "P001": {
  "O3": f"Hippocampus tau PET SUVR is less strongly associated with cognitive decline {D} than amygdala tau PET SUVR.",
  "O4": "Cognitive decline, measured as a more negative annual change in MMSE, is more strongly tied to tau PET SUVR in the amygdala than to tau PET SUVR in the hippocampus.",
  "O5": f"Consistent with prior reports, our data suggest that amygdala tau PET SUVR is more strongly associated with cognitive decline {D} than hippocampus tau PET SUVR.",
  "O6": "On tau PET, the amount of tau in the amygdala is more closely tied to how fast people's MMSE scores drop each year than the amount of tau in the hippocampus is."},
 "P002": {
  "O1": "Poorer preservation of MMSE scores over time (a larger yearly MMSE loss) is specifically driven by amyloid in the isthmus cingulate rather than in the precuneus.",
  "O3": f"Amyloid in the precuneus drives cognitive decline {D} less than amyloid in the isthmus cingulate does.",
  "O5": f"Although causality cannot be established in an observational study, cognitive decline {D} appears to be specifically driven by amyloid in the isthmus cingulate rather than in the precuneus.",
  "O6": "It is amyloid build-up in the isthmus cingulate, more than in the precuneus, that drives how quickly people lose MMSE points each year."},
 "P003": {
  "O1": "A larger yearly loss of MMSE points is specifically driven by tau in the amygdala rather than in the hippocampus.",
  "O3": f"Tau in the hippocampus drives cognitive decline {D} less than tau in the amygdala does.",
  "O4": f"It is tau in the amygdala, rather than tau in the hippocampus, by which cognitive decline {D} is specifically driven.",
  "O6": "How quickly people lose MMSE points each year depends on tau tangles in the amygdala more than on tau tangles in the hippocampus."},
 "P004": {
  "O1": "Higher amyloid PET SUVR in the lateral occipital cortex is associated with a larger annual decline in MMSE.",
  "O3": "Lower amyloid PET SUVR in the lateral occipital cortex is associated with slower cognitive decline (a less negative annual change in MMSE).",
  "O4": "A more negative annual change in MMSE, i.e. cognitive decline, accompanies higher amyloid PET SUVR in the lateral occipital cortex.",
  "O5": f"In line with earlier imaging work, these results indicate that higher amyloid PET SUVR in the lateral occipital cortex is associated with cognitive decline {D}."},
 "P005": {
  "O1": "Higher amyloid PET SUVR in the medial orbitofrontal cortex is associated with poorer preservation of MMSE scores from year to year.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is associated with higher amyloid PET SUVR in the medial orbitofrontal cortex.",
  "O5": f"Consistent with prior reports, our data suggest that higher amyloid PET SUVR in the medial orbitofrontal cortex is associated with cognitive decline {D}.",
  "O6": "People with more amyloid in the medial orbitofrontal cortex on their PET scans tend to lose MMSE points faster each year."},
 "P006": {
  "O1": "Higher amyloid PET SUVR in the middle temporal gyrus is associated with a larger yearly drop in MMSE score.",
  "O3": "Lower amyloid PET SUVR in the middle temporal gyrus is associated with better preservation of MMSE scores (a less negative annual change in MMSE).",
  "O5": f"Although these observational data cannot establish causality, they suggest that higher amyloid PET SUVR in the middle temporal gyrus is associated with cognitive decline {D}.",
  "O6": "People whose PET scans show more amyloid in the middle temporal gyrus tend to lose MMSE points faster over the years."},
 "P007": {
  "O1": "Higher amyloid PET SUVR in the posterior cingulate is associated with a larger annual loss of MMSE points.",
  "O4": "A more negative annual change in MMSE (cognitive decline) is associated with higher posterior cingulate amyloid PET SUVR.",
  "O5": f"As hypothesised, higher amyloid PET SUVR in the posterior cingulate appears to be associated with cognitive decline {D}.",
  "O6": "The more amyloid a person's PET scan shows in the posterior cingulate, the faster their MMSE score tends to fall each year."},
 "P008": {
  "O1": "Higher amyloid PET SUVR in the precuneus is associated with poorer maintenance of MMSE scores over time.",
  "O3": "Lower amyloid PET SUVR in the precuneus is associated with slower cognitive decline (a less negative annual change in MMSE).",
  "O4": "Cognitive decline, expressed as a more negative annual change in MMSE, is linked to higher amyloid PET SUVR in the precuneus.",
  "O6": "People with more amyloid in the precuneus on PET tend to see their MMSE scores slip faster year after year."},
 "P009": {
  "O1": "Higher amyloid PET SUVR in the superior frontal gyrus is associated with a larger annual decline in MMSE.",
  "O3": "Lower amyloid PET SUVR in the superior frontal gyrus is associated with slower cognitive decline (a less negative annual change in MMSE).",
  "O4": "A more negative annual change in MMSE is observed in association with higher amyloid PET SUVR in the superior frontal gyrus.",
  "O6": "People who have more amyloid in the superior frontal gyrus on PET tend to lose MMSE points faster each year."},
 "P010": {
  "O1": "Higher tau PET SUVR in the amygdala is associated with a greater yearly loss of MMSE points.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is associated with higher tau PET SUVR in the amygdala.",
  "O5": f"Taken together with previous imaging studies, our findings suggest that higher tau PET SUVR in the amygdala is associated with cognitive decline {D}.",
  "O6": "People with more tau in the amygdala on PET tend to lose MMSE points faster each year."},
 "P011": {
  "O1": "Higher tau PET SUVR in the entorhinal cortex is associated with poorer preservation of MMSE scores over time.",
  "O4": "A more negative annual change in MMSE, reflecting cognitive decline, goes along with higher tau PET SUVR in the entorhinal cortex.",
  "O5": f"Consistent with prior reports, our data suggest that higher tau PET SUVR in the entorhinal cortex is associated with cognitive decline {D}.",
  "O6": "The more tau the PET scan shows in the entorhinal cortex, the faster a person's MMSE score tends to drop each year."},
 "P012": {
  "O1": "Higher tau PET SUVR in the hippocampus is associated with a larger yearly MMSE decline.",
  "O3": "Lower tau PET SUVR in the hippocampus is associated with slower cognitive decline (a less negative annual change in MMSE).",
  "O4": f"Cognitive decline {D} is linked to higher hippocampal tau PET SUVR.",
  "O6": "People with more tau in the hippocampus on PET tend to lose MMSE points faster over time."},
 "P013": {
  "O3": "Lower tau PET SUVR in the lateral occipital cortex is associated with slower cognitive decline (a less negative annual change in MMSE).",
  "O4": "A more negative annual change in MMSE (cognitive decline) is associated with higher tau PET SUVR in the lateral occipital cortex.",
  "O5": f"Although causality cannot be inferred, higher tau PET SUVR in the lateral occipital cortex appears to be associated with cognitive decline {D}.",
  "O6": "People with more tau in the lateral occipital cortex on PET tend to lose MMSE points faster each year."},
 "P014": {
  "O1": "Higher tau PET SUVR in the precuneus is associated with a larger annual loss on the MMSE.",
  "O4": "Cognitive decline, measured as a more negative annual change in MMSE, is associated with higher precuneus tau PET SUVR.",
  "O5": f"In keeping with earlier work, these data indicate that higher tau PET SUVR in the precuneus is associated with cognitive decline {D}.",
  "O6": "The more tau a person has in the precuneus on PET, the faster their MMSE score tends to fall each year."},
 "P015": {
  "O1": "Hippocampus tau PET SUVR is more strongly associated with a larger yearly MMSE decline than amygdala tau PET SUVR.",
  "O3": f"Amygdala tau PET SUVR is less strongly associated with cognitive decline {D} than hippocampus tau PET SUVR.",
  "O5": f"Consistent with prior reports, our data suggest that hippocampus tau PET SUVR is more strongly associated with cognitive decline {D} than amygdala tau PET SUVR.",
  "O6": "How fast people lose MMSE points each year is tied more closely to tau in the hippocampus than to tau in the amygdala, as seen on PET."},
 "P016": {
  "O1": "Isthmus cingulate amyloid PET SUVR is more strongly associated with a larger annual loss of MMSE points than precuneus amyloid PET SUVR.",
  "O3": f"Precuneus amyloid PET SUVR is less strongly associated with cognitive decline {D} than isthmus cingulate amyloid PET SUVR.",
  "O5": f"Although these results require replication, isthmus cingulate amyloid PET SUVR appears to be more strongly associated with cognitive decline {D} than precuneus amyloid PET SUVR.",
  "O6": "How fast people's MMSE scores drop each year is more closely tied to amyloid in the isthmus cingulate than to amyloid in the precuneus, as seen on PET."},
 "P017": {
  "O1": "Precuneus amyloid PET SUVR is more strongly associated with poorer preservation of MMSE scores over time than isthmus cingulate amyloid PET SUVR.",
  "O3": f"Isthmus cingulate amyloid PET SUVR is less strongly associated with cognitive decline {D} than precuneus amyloid PET SUVR.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is more strongly associated with amyloid PET SUVR in the precuneus than with amyloid PET SUVR in the isthmus cingulate.",
  "O6": "On PET, amyloid in the precuneus is more closely linked to how quickly people lose MMSE points each year than amyloid in the isthmus cingulate is."},
 "P018": {
  "O3": f"Hippocampus tau PET SUVR is less strongly associated with cognitive decline {B} than amygdala tau PET SUVR.",
  "O4": "Cognitive decline (a larger annual decline in MMSE) is more strongly associated with tau PET SUVR in the amygdala than with tau PET SUVR in the hippocampus.",
  "O5": f"Consistent with prior reports, our data suggest that amygdala tau PET SUVR is more strongly associated with cognitive decline {B} than hippocampus tau PET SUVR.",
  "O6": "How many MMSE points people lose each year is tied more closely to tau in the amygdala than to tau in the hippocampus, as seen on PET."},
 "P019": {
  "O1": "A more negative annual change in MMSE is specifically driven by amyloid in the isthmus cingulate rather than in the precuneus.",
  "O3": f"Amyloid in the precuneus drives cognitive decline {B} less than amyloid in the isthmus cingulate does.",
  "O4": f"It is amyloid in the isthmus cingulate, rather than in the precuneus, that specifically drives cognitive decline {B}.",
  "O5": f"Taken together with earlier imaging work, these results suggest that cognitive decline {B} is specifically driven by amyloid in the isthmus cingulate rather than in the precuneus."},
 "P020": {
  "O3": f"Tau in the hippocampus drives cognitive decline {B} less than tau in the amygdala does.",
  "O4": f"It is tau in the amygdala, rather than in the hippocampus, that specifically drives cognitive decline {B}.",
  "O5": f"Although causality cannot be established, cognitive decline {B} appears to be specifically driven by tau in the amygdala rather than in the hippocampus.",
  "O6": "How many MMSE points people lose each year depends on tau in the amygdala more than on tau in the hippocampus."},
 "P021": {
  "O1": "Higher amyloid PET SUVR in the middle temporal gyrus is associated with a more negative annual change in MMSE.",
  "O3": "Lower amyloid PET SUVR in the middle temporal gyrus is associated with slower cognitive decline (a smaller annual decline in MMSE).",
  "O5": f"In line with prior studies, our data suggest that higher amyloid PET SUVR in the middle temporal gyrus is associated with cognitive decline {B}.",
  "O6": "People whose PET scans show more amyloid in the middle temporal gyrus tend to lose more MMSE points each year."},
 "P022": {
  "O1": "Higher amyloid PET SUVR in the posterior cingulate is associated with poorer preservation of MMSE scores over time.",
  "O4": "A larger annual decline in MMSE (cognitive decline) is associated with higher amyloid PET SUVR in the posterior cingulate.",
  "O5": f"As expected, higher amyloid PET SUVR in the posterior cingulate appears to be associated with cognitive decline {B}.",
  "O6": "The more amyloid a person's PET scan shows in the posterior cingulate, the more MMSE points they tend to lose each year."},
 "P023": {
  "O1": "Higher amyloid PET SUVR in the precuneus is associated with a more negative annual change in MMSE.",
  "O3": "Lower amyloid PET SUVR in the precuneus is associated with slower cognitive decline (a smaller annual decline in MMSE).",
  "O4": "Cognitive decline, expressed as a larger annual decline in MMSE, is linked to higher amyloid PET SUVR in the precuneus.",
  "O6": "People with more amyloid in the precuneus on PET tend to lose more MMSE points per year."},
 "P024": {
  "O3": "Lower tau PET SUVR in the amygdala is associated with slower cognitive decline (a smaller annual decline in MMSE).",
  "O4": "A larger annual decline in MMSE, reflecting cognitive decline, goes along with higher tau PET SUVR in the amygdala.",
  "O5": f"Consistent with prior reports, our data suggest that higher tau PET SUVR in the amygdala is associated with cognitive decline {B}.",
  "O6": "People with more tau in the amygdala on PET tend to lose more MMSE points each year."},
 "P025": {
  "O1": "Higher tau PET SUVR in the entorhinal cortex is associated with a more negative annual change in MMSE.",
  "O3": "Lower tau PET SUVR in the entorhinal cortex is associated with better preservation of MMSE scores (a smaller annual decline in MMSE).",
  "O5": f"Although causality cannot be established, higher tau PET SUVR in the entorhinal cortex appears to be associated with cognitive decline {B}.",
  "O6": "The more tau the PET scan shows in the entorhinal cortex, the more MMSE points a person tends to lose each year."},
 "P026": {
  "O3": "Lower tau PET SUVR in the hippocampus is associated with slower cognitive decline (a smaller annual decline in MMSE).",
  "O4": "Cognitive decline (a larger annual decline in MMSE) is associated with higher hippocampal tau PET SUVR.",
  "O5": f"Taken together with previous imaging studies, our findings suggest that higher tau PET SUVR in the hippocampus is associated with cognitive decline {B}.",
  "O6": "People with more tau in the hippocampus on PET tend to lose more MMSE points per year."},
 "P027": {
  "O1": "Hippocampus tau PET SUVR is more strongly associated with a more negative annual change in MMSE than amygdala tau PET SUVR.",
  "O3": f"Amygdala tau PET SUVR is less strongly associated with cognitive decline {B} than hippocampus tau PET SUVR.",
  "O4": "Cognitive decline (a larger annual decline in MMSE) is more strongly associated with tau PET SUVR in the hippocampus than with tau PET SUVR in the amygdala.",
  "O6": "How many MMSE points people lose each year is tied more closely to tau in the hippocampus than to tau in the amygdala, as seen on PET."},
 "P028": {
  "O1": "Isthmus cingulate amyloid PET SUVR is more strongly associated with poorer preservation of MMSE scores over time than precuneus amyloid PET SUVR.",
  "O3": f"Precuneus amyloid PET SUVR is less strongly associated with cognitive decline {B} than isthmus cingulate amyloid PET SUVR.",
  "O5": f"Although these results require replication, isthmus cingulate amyloid PET SUVR appears to be more strongly associated with cognitive decline {B} than precuneus amyloid PET SUVR.",
  "O6": "How many MMSE points people lose each year is more closely tied to amyloid in the isthmus cingulate than to amyloid in the precuneus, as seen on PET."},
 "P029": {
  "O1": "Precuneus amyloid PET SUVR is more strongly associated with a more negative annual change in MMSE than isthmus cingulate amyloid PET SUVR.",
  "O3": f"Isthmus cingulate amyloid PET SUVR is less strongly associated with cognitive decline {B} than precuneus amyloid PET SUVR.",
  "O5": f"Consistent with prior reports, our data suggest that precuneus amyloid PET SUVR is more strongly associated with cognitive decline {B} than isthmus cingulate amyloid PET SUVR.",
  "O6": "On PET, amyloid in the precuneus is more closely linked to how many MMSE points people lose each year than amyloid in the isthmus cingulate is."},
 "P030": {
  "O2": f"Inferior temporal hypometabolism on FDG PET is associated with cognitive decline {D} independently of FDG PET meta-ROI SUVR.",
  "O3": "Higher inferior temporal FDG PET SUVR is associated with slower cognitive decline (a less negative annual change in MMSE) independently of FDG PET meta-ROI SUVR.",
  "O4": "Independently of FDG PET meta-ROI SUVR, cognitive decline (a more negative annual change in MMSE) is associated with lower inferior temporal FDG PET SUVR.",
  "O7": f"Lower inferior temporal FDG PET SUVR is associated with cognitive decline {D} even after controlling for FDG PET meta-ROI SUVR."},
 "P031": {
  "O3": "Younger age is associated with slower cognitive decline (a less negative annual change in MMSE) independently of cortical amyloid PET SUVR.",
  "O4": "Independently of cortical amyloid PET SUVR, cognitive decline (a more negative annual change in MMSE) is associated with older age.",
  "O5": f"Consistent with prior reports, our data suggest that older age is associated with cognitive decline {D} independently of cortical amyloid PET SUVR.",
  "O7": f"Older age is associated with cognitive decline {D} over and above cortical amyloid PET SUVR."},
 "P032": {
  "O2": f"Precuneus hypometabolism on FDG PET is associated with cognitive decline {D} independently of FDG PET meta-ROI SUVR.",
  "O3": "Higher precuneus FDG PET SUVR is associated with slower cognitive decline (a less negative annual change in MMSE) independently of FDG PET meta-ROI SUVR.",
  "O4": "Independently of FDG PET meta-ROI SUVR, a more negative annual change in MMSE (cognitive decline) is associated with lower precuneus FDG PET SUVR.",
  "O6": "Even setting aside overall FDG PET meta-ROI uptake, people whose precuneus takes up less sugar on FDG PET tend to lose MMSE points faster each year."},
 "P033": {
  "O1": "Lower inferior temporal FDG PET SUVR has a direct effect on poorer preservation of MMSE scores over time that is not explained by other measured imaging, genetic or demographic variables.",
  "O2": f"Inferior temporal hypometabolism on FDG PET has a direct effect on cognitive decline {D} that is not explained by other measured imaging, genetic or demographic variables.",
  "O5": f"Although causal language should be used with caution, our data suggest that lower inferior temporal FDG PET SUVR has a direct effect on cognitive decline {D} that is not explained by other measured imaging, genetic or demographic variables.",
  "O6": "Less sugar uptake in the inferior temporal lobe on FDG PET leads directly to faster yearly MMSE losses, and this is not explained by any of the other imaging, genetic or demographic measures that were collected."},
 "P034": {
  "O1": "A higher number of APOE e4 alleles has a direct effect on poorer preservation of MMSE scores over time that is not explained by other measured imaging, genetic or demographic variables.",
  "O3": "A lower number of APOE e4 alleles has a direct effect on slower cognitive decline (a less negative annual change in MMSE) that is not explained by other measured imaging, genetic or demographic variables.",
  "O6": "Each extra copy of the APOE e4 gene variant directly speeds up the yearly loss of MMSE points, and this is not explained by any of the other imaging, genetic or demographic measures collected.",
  "O7": f"A higher number of APOE e4 alleles is associated with cognitive decline {D} even after accounting for all other measured imaging, genetic and demographic variables."},
 "P035": {
  "O1": "Lower hippocampal volume (fraction of intracranial volume) has a direct effect on a larger yearly MMSE decline that is not explained by other measured imaging, genetic or demographic variables.",
  "O2": f"Hippocampal atrophy (a smaller hippocampal volume as a fraction of intracranial volume) has a direct effect on cognitive decline {D} that is not explained by other measured imaging, genetic or demographic variables.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is directly affected by lower hippocampal volume (fraction of intracranial volume), an effect not explained by other measured imaging, genetic or demographic variables.",
  "O7": f"Lower hippocampal volume (fraction of intracranial volume) is associated with cognitive decline {D} over and above all other measured imaging, genetic and demographic variables."},
 "P036": {
  "O3": "Lower inferior temporal tau PET SUVR is associated with slower cognitive decline (a less negative annual change in MMSE) independently of precuneus tau PET SUVR.",
  "O5": f"Consistent with prior reports, our data suggest that higher inferior temporal tau PET SUVR is associated with cognitive decline {D} independently of precuneus tau PET SUVR.",
  "O6": "Even when tau in the precuneus is taken into account, people with more tau in the inferior temporal lobe on PET tend to lose MMSE points faster each year.",
  "O7": f"Higher inferior temporal tau PET SUVR is associated with cognitive decline {D}, and this is not explained by precuneus tau PET SUVR."},
 "P037": {
  "O1": "Higher inferior temporal tau PET SUVR is associated with a larger yearly MMSE decline independently of entorhinal tau PET SUVR.",
  "O3": "Lower inferior temporal tau PET SUVR is associated with slower cognitive decline (a less negative annual change in MMSE) independently of entorhinal tau PET SUVR.",
  "O5": f"Although these findings need replication, higher inferior temporal tau PET SUVR appears to be associated with cognitive decline {D} independently of entorhinal tau PET SUVR.",
  "O7": f"Higher inferior temporal tau PET SUVR is associated with cognitive decline {D} even when entorhinal tau PET SUVR is taken into account."},
 "P038": {
  "O1": "Lower FDG PET meta-ROI SUVR is associated with poorer preservation of MMSE scores over time independently of hippocampal volume (fraction of intracranial volume).",
  "O3": "Higher FDG PET meta-ROI SUVR is associated with slower cognitive decline (a less negative annual change in MMSE) independently of hippocampal volume (fraction of intracranial volume).",
  "O5": f"In line with earlier work, these data indicate that lower FDG PET meta-ROI SUVR is associated with cognitive decline {D} independently of hippocampal volume (fraction of intracranial volume).",
  "O6": "Regardless of how large their hippocampus is relative to head size, people with lower FDG PET uptake in the meta-ROI tend to lose MMSE points faster each year."},
 "P039": {
  "O1": "Higher cortical amyloid PET SUVR has a direct effect on a larger yearly MMSE decline that is not explained by the number of APOE e4 alleles or other measured variables.",
  "O3": "Lower cortical amyloid PET SUVR has a direct effect on slower cognitive decline (a less negative annual change in MMSE) that is not explained by the number of APOE e4 alleles or other measured variables.",
  "O6": "More amyloid across the cortex on PET directly speeds up the yearly loss of MMSE points, and this is not explained by how many APOE e4 copies a person carries or by anything else that was measured.",
  "O7": f"Higher cortical amyloid PET SUVR is associated with cognitive decline {D} over and above the number of APOE e4 alleles and the other measured variables."},
 "P040": {
  "O4": "Cognitive decline (a more negative annual change in MMSE) is directly affected by lower FDG PET meta-ROI SUVR, an effect not explained by hippocampal volume (fraction of intracranial volume) or other measured variables.",
  "O5": f"Although causal language should be used with caution, our data suggest that lower FDG PET meta-ROI SUVR has a direct effect on cognitive decline {D} that is not explained by hippocampal volume (fraction of intracranial volume) or other measured variables.",
  "O6": "Lower sugar uptake in the FDG PET meta-ROI directly speeds up the yearly loss of MMSE points, and this is not explained by hippocampal size relative to head size or by anything else that was measured.",
  "O7": f"Lower FDG PET meta-ROI SUVR is associated with cognitive decline {D} even after controlling for hippocampal volume (fraction of intracranial volume) and the other measured variables."},
 "P041": {
  "O4": "Cognitive decline (a more negative annual change in MMSE) is directly affected by higher inferior temporal tau PET SUVR, an effect not explained by entorhinal tau PET SUVR or other measured variables.",
  "O5": f"Consistent with prior reports, our data suggest that higher inferior temporal tau PET SUVR has a direct effect on cognitive decline {D} that is not explained by entorhinal tau PET SUVR or other measured variables.",
  "O6": "More tau in the inferior temporal lobe on PET directly speeds up the yearly loss of MMSE points, and this is not explained by tau in the entorhinal cortex or by anything else that was measured.",
  "O7": f"Higher inferior temporal tau PET SUVR is associated with cognitive decline {D} over and above entorhinal tau PET SUVR and the other measured variables."},
 "P042": {
  "O1": "Inferior parietal FDG PET SUVR is more strongly associated with a larger yearly MMSE decline than posterior cingulate FDG PET SUVR.",
  "O2": f"Inferior parietal hypometabolism is more strongly associated with cognitive decline {D} than posterior cingulate hypometabolism.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is more strongly associated with FDG PET SUVR in the inferior parietal cortex than with FDG PET SUVR in the posterior cingulate.",
  "O5": f"Although these results require replication, inferior parietal FDG PET SUVR appears to be more strongly associated with cognitive decline {D} than posterior cingulate FDG PET SUVR."},
 "P043": {
  "O1": "Precuneus amyloid PET SUVR is more strongly associated with poorer preservation of MMSE scores over time than superior frontal amyloid PET SUVR.",
  "O3": f"Superior frontal amyloid PET SUVR is less strongly associated with cognitive decline {D} than precuneus amyloid PET SUVR.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is more strongly associated with amyloid PET SUVR in the precuneus than with amyloid PET SUVR in the superior frontal gyrus.",
  "O6": "On PET, amyloid in the precuneus is more closely linked to how fast people lose MMSE points each year than amyloid in the superior frontal gyrus is."},
 "P044": {
  "O1": "Superior frontal amyloid PET SUVR is more strongly associated with a larger yearly MMSE decline than precuneus amyloid PET SUVR.",
  "O3": f"Precuneus amyloid PET SUVR is less strongly associated with cognitive decline {D} than superior frontal amyloid PET SUVR.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is more strongly associated with amyloid PET SUVR in the superior frontal gyrus than with amyloid PET SUVR in the precuneus.",
  "O6": "How fast people lose MMSE points each year is more closely tied to amyloid in the superior frontal gyrus than to amyloid in the precuneus, as seen on PET."},
 "P045": {
  "O1": "A larger yearly loss of MMSE points is specifically driven by precuneus tau rather than entorhinal tau.",
  "O3": f"Entorhinal tau drives cognitive decline {D} less than precuneus tau does.",
  "O4": f"It is precuneus tau, rather than entorhinal tau, that specifically drives cognitive decline {D}.",
  "O5": f"Taken together with earlier imaging work, these results suggest that cognitive decline {D} is specifically driven by precuneus tau rather than entorhinal tau."},
 "P046": {
  "O1": "Poorer preservation of MMSE scores over time is specifically driven by precuneus amyloid rather than superior frontal amyloid.",
  "O3": f"Superior frontal amyloid drives cognitive decline {D} less than precuneus amyloid does.",
  "O5": f"Although causality cannot be established, cognitive decline {D} appears to be specifically driven by precuneus amyloid rather than superior frontal amyloid.",
  "O6": "How quickly people lose MMSE points each year depends on amyloid in the precuneus more than on amyloid in the superior frontal gyrus."},
 "P047": {
  "O3": f"Inferior temporal tau drives cognitive decline {D} less than precuneus tau does.",
  "O4": f"It is precuneus tau, rather than inferior temporal tau, that specifically drives cognitive decline {D}.",
  "O5": f"Consistent with prior reports, our data suggest that cognitive decline {D} is specifically driven by precuneus tau rather than inferior temporal tau.",
  "O6": "How quickly people lose MMSE points each year depends on tau in the precuneus more than on tau in the inferior temporal lobe."},
 "P048": {
  "O1": "Entorhinal tau PET SUVR is more strongly associated with a larger yearly MMSE decline than inferior temporal tau PET SUVR.",
  "O3": f"Inferior temporal tau PET SUVR is less strongly associated with cognitive decline {D} than entorhinal tau PET SUVR.",
  "O5": f"Although these results require replication, entorhinal tau PET SUVR appears to be more strongly associated with cognitive decline {D} than inferior temporal tau PET SUVR.",
  "O6": "How fast people lose MMSE points each year is tied more closely to tau in the entorhinal cortex than to tau in the inferior temporal lobe, as seen on PET."},
 "P049": {
  "O1": "Inferior temporal tau PET SUVR is more strongly associated with poorer preservation of MMSE scores over time than precuneus tau PET SUVR.",
  "O3": f"Precuneus tau PET SUVR is less strongly associated with cognitive decline {D} than inferior temporal tau PET SUVR.",
  "O5": f"Consistent with prior reports, our data suggest that inferior temporal tau PET SUVR is more strongly associated with cognitive decline {D} than precuneus tau PET SUVR.",
  "O6": "On PET, tau in the inferior temporal lobe is more closely linked to how fast people lose MMSE points each year than tau in the precuneus is."},
 "P050": {
  "O1": "Entorhinal tau PET SUVR is more strongly associated with a larger annual loss of MMSE points than precuneus tau PET SUVR.",
  "O3": f"Precuneus tau PET SUVR is less strongly associated with cognitive decline {D} than entorhinal tau PET SUVR.",
  "O5": f"In line with earlier work, these data indicate that entorhinal tau PET SUVR is more strongly associated with cognitive decline {D} than precuneus tau PET SUVR.",
  "O6": "How fast people lose MMSE points each year is tied more closely to tau in the entorhinal cortex than to tau in the precuneus, as seen on PET."},
 "P051": {
  "O1": "A larger yearly loss of MMSE points is specifically driven by entorhinal tau rather than fusiform tau.",
  "O4": f"It is entorhinal tau, rather than fusiform tau, that specifically drives cognitive decline {D}.",
  "O5": f"Although causality cannot be established, cognitive decline {D} appears to be specifically driven by entorhinal tau rather than fusiform tau.",
  "O6": "How quickly people lose MMSE points each year depends on tau in the entorhinal cortex more than on tau in the fusiform gyrus."},
 "P052": {
  "O1": "Poorer preservation of MMSE scores over time is specifically driven by entorhinal tau rather than precuneus tau.",
  "O3": f"Precuneus tau drives cognitive decline {D} less than entorhinal tau does.",
  "O4": f"It is entorhinal tau, rather than precuneus tau, that specifically drives cognitive decline {D}.",
  "O6": "How quickly people lose MMSE points each year depends on tau in the entorhinal cortex more than on tau in the precuneus."},
 "P053": {
  "O1": "A larger yearly loss of MMSE points is specifically driven by posterior cingulate hypometabolism rather than inferior parietal hypometabolism.",
  "O3": f"Inferior parietal hypometabolism drives cognitive decline {D} less than posterior cingulate hypometabolism does.",
  "O4": f"It is posterior cingulate hypometabolism, rather than inferior parietal hypometabolism, that specifically drives cognitive decline {D}.",
  "O6": "How quickly people lose MMSE points each year depends on reduced sugar use in the posterior cingulate more than on reduced sugar use in the inferior parietal cortex, as seen on FDG PET."},
 "P054": {
  "O3": "Higher hippocampal volume (fraction of intracranial volume) is associated with slower cognitive decline (a less negative annual change in MMSE) only in women, not in men.",
  "O4": "Only in women, not in men, is cognitive decline (a more negative annual change in MMSE) associated with lower hippocampal volume (fraction of intracranial volume).",
  "O5": f"Consistent with prior reports, our data suggest that lower hippocampal volume (fraction of intracranial volume) is associated with cognitive decline {D} only in women, not in men.",
  "O6": "Women with smaller hippocampi relative to head size tend to lose MMSE points faster each year, but this is not true for men."},
 "P055": {
  "O1": "The association between hippocampal volume (fraction of intracranial volume) and a larger yearly MMSE decline is weaker in women than in men.",
  "O3": f"The association between hippocampal volume (fraction of intracranial volume) and cognitive decline {D} is stronger in men than in women.",
  "O6": "The link between having a smaller hippocampus relative to head size and losing MMSE points faster each year is weaker in women than in men.",
  "O8": f"The association between hippocampal volume (fraction of intracranial volume) and cognitive decline {D} is attenuated in women relative to men."},
 "P056": {
  "O3": f"The association between hippocampal volume (fraction of intracranial volume) and cognitive decline {D} is weaker in men than in women.",
  "O4": "In women more than in men, cognitive decline (a more negative annual change in MMSE) is associated with hippocampal volume (fraction of intracranial volume).",
  "O6": "The link between having a smaller hippocampus relative to head size and losing MMSE points faster each year is stronger in women than in men.",
  "O8": f"The association between hippocampal volume (fraction of intracranial volume) and cognitive decline {D} is largely confined to women, with little association in men."},
 "P057": {
  "O3": f"Lower FDG PET meta-ROI SUVR matters more for cognitive decline {D} in participants younger than 75 than in participants aged 75 or older.",
  "O5": f"Although these findings need replication, lower FDG PET meta-ROI SUVR appears to matter less for cognitive decline {D} in participants aged 75 or older than in participants younger than 75.",
  "O6": "Low FDG PET uptake in the meta-ROI makes less difference to how fast people aged 75 or over lose MMSE points each year than it does for people under 75.",
  "O8": f"The link between lower FDG PET meta-ROI SUVR and cognitive decline {D} is attenuated in participants aged 75 or older compared with those younger than 75."},
 "P058": {
  "O3": f"In women, hippocampal volume (fraction of intracranial volume) is related to cognitive decline {D}; in men there is no such link.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is linked to hippocampal volume (fraction of intracranial volume) only in women and is unrelated to it in men.",
  "O6": "For men, hippocampal size relative to head size has nothing to do with how fast they lose MMSE points each year; the link is only seen in women.",
  "O8": f"The link between hippocampal volume (fraction of intracranial volume) and cognitive decline {D} is present in women but absent in men."},
 "P059": {
  "O1": "Higher inferior temporal tau PET SUVR matters more for a larger yearly MMSE decline in APOE e4 carriers.",
  "O3": f"Higher inferior temporal tau PET SUVR matters less for cognitive decline {D} in APOE e4 non-carriers.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) depends more on higher inferior temporal tau PET SUVR among APOE e4 carriers.",
  "O5": f"Consistent with prior reports, our data suggest that higher inferior temporal tau PET SUVR matters more for cognitive decline {D} in APOE e4 carriers."},
 "P060": {
  "O1": "The association between FDG PET meta-ROI SUVR and a larger yearly MMSE decline is stronger in participants aged 75 or older than in participants younger than 75.",
  "O2": f"The association between FDG PET meta-ROI hypometabolism and cognitive decline {D} is stronger in participants aged 75 or older than in participants younger than 75.",
  "O3": f"The association between FDG PET meta-ROI SUVR and cognitive decline {D} is weaker in participants younger than 75 than in participants aged 75 or older.",
  "O4": "In participants aged 75 or older, more than in participants younger than 75, cognitive decline (a more negative annual change in MMSE) is associated with FDG PET meta-ROI SUVR."},
 "P061": {
  "O3": "Higher FDG PET meta-ROI SUVR is associated with slower cognitive decline (a less negative annual change in MMSE) only in participants aged 75 or older, not in participants younger than 75.",
  "O4": "Only in participants aged 75 or older, not in those younger than 75, is cognitive decline (a more negative annual change in MMSE) associated with lower FDG PET meta-ROI SUVR.",
  "O6": "People aged 75 or over with low FDG PET uptake in the meta-ROI tend to lose MMSE points faster each year, but this does not hold for people under 75.",
  "O8": f"The association of lower FDG PET meta-ROI SUVR with cognitive decline {D} is absent in participants younger than 75 and present only in those aged 75 or older."},
 "P062": {
  "O3": f"The association between cortical amyloid PET SUVR and cognitive decline {D} is weaker in APOE e4 non-carriers than in APOE e4 carriers.",
  "O4": "In APOE e4 carriers more than in non-carriers, cognitive decline (a more negative annual change in MMSE) is associated with cortical amyloid PET SUVR.",
  "O5": f"Although these findings need replication, the association between cortical amyloid PET SUVR and cognitive decline {D} appears to be stronger in APOE e4 carriers than in APOE e4 non-carriers.",
  "O8": f"The association between cortical amyloid PET SUVR and cognitive decline {D} is attenuated in APOE e4 non-carriers relative to carriers."},
 "P063": {
  "O1": "Higher cortical amyloid PET SUVR matters more for poorer preservation of MMSE scores over time in APOE e4 carriers.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) depends more on higher cortical amyloid PET SUVR among APOE e4 carriers.",
  "O5": f"Consistent with prior reports, our data suggest that higher cortical amyloid PET SUVR matters more for cognitive decline {D} in APOE e4 carriers.",
  "O6": "For people who carry the APOE e4 gene variant, having more amyloid across the cortex on PET makes a bigger difference to how fast they lose MMSE points each year."},
 "P064": {
  "O2": f"In participants younger than 75, FDG PET meta-ROI hypometabolism is unrelated to cognitive decline {D}; its link with decline is confined to participants aged 75 or older.",
  "O3": f"In participants aged 75 or older, FDG PET meta-ROI SUVR is related to cognitive decline {D}; in participants younger than 75 there is no such link.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) is linked to FDG PET meta-ROI SUVR only in participants aged 75 or older and is unrelated to it in those younger than 75.",
  "O5": f"Although these findings need replication, FDG PET meta-ROI SUVR appears unrelated to cognitive decline {D} in participants younger than 75, its link with decline being confined to participants aged 75 or older."},
 "P065": {
  "O3": f"Higher temporal meta-ROI tau PET SUVR matters less for cognitive decline {D} in amyloid-negative participants.",
  "O4": "Cognitive decline (a more negative annual change in MMSE) depends more on higher temporal meta-ROI tau PET SUVR among amyloid-positive participants.",
  "O5": f"Consistent with prior reports, our data suggest that higher temporal meta-ROI tau PET SUVR matters more for cognitive decline {D} in amyloid-positive participants.",
  "O8": f"The link between higher temporal meta-ROI tau PET SUVR and cognitive decline {D} is largely restricted to amyloid-positive participants."},
 "P066": {
  "O3": "Lower lateral occipital tau SUVR is associated with lower MMSE scores.",
  "O4": "Higher MMSE scores are associated with higher lateral occipital tau SUVR.",
  "O5": "Contrary to expectation, our data suggest that higher lateral occipital tau SUVR is associated with higher MMSE scores.",
  "O6": "People with more tau in the lateral occipital cortex on PET tend to score higher on the MMSE."},
 "P067": {
  "O1": "Higher entorhinal tau SUVR predicts a lower likelihood of remaining free of progression to a worse clinical diagnosis.",
  "O3": "Lower entorhinal tau SUVR predicts remaining free of progression to a worse clinical diagnosis.",
  "O4": "Progression to a worse clinical diagnosis is predicted by higher entorhinal tau SUVR.",
  "O6": "People with more tau in the entorhinal cortex on PET are more likely to move on to a more severe diagnosis later."},
 "P068": {
  "O1": "Higher posterior cingulate amyloid SUVR is associated with a less favourable global CDR rating.",
  "O3": "Lower posterior cingulate amyloid SUVR is associated with a lower global CDR.",
  "O4": "A higher global CDR is associated with higher posterior cingulate amyloid SUVR.",
  "O6": "People with more amyloid in the posterior cingulate on PET tend to have a higher (more impaired) overall Clinical Dementia Rating."},
 "P069": {
  "O2": "Less superior frontal hypometabolism is associated with faster increase in CDR sum of boxes.",
  "O3": "Lower superior frontal FDG SUVR is associated with slower increase in CDR sum of boxes.",
  "O4": "A faster increase in CDR sum of boxes is associated with higher superior frontal FDG SUVR.",
  "O6": "People whose superior frontal cortex takes up more sugar on FDG PET tend to have their CDR sum of boxes rise faster over time."},
 "P070": {
  "O2": "Greater hippocampal atrophy (a smaller hippocampal-to-intracranial volume ratio) is associated with lower MMSE scores.",
  "O3": "A larger hippocampal-to-intracranial volume ratio is associated with higher MMSE scores.",
  "O4": "Lower MMSE scores are associated with a smaller hippocampal-to-intracranial volume ratio.",
  "O6": "People whose hippocampus is smaller relative to their head size tend to score lower on the MMSE."},
 "P071": {
  "O1": "Higher parahippocampal tau SUVR is associated with poorer performance on the ADAS-Cog 13.",
  "O3": "Lower parahippocampal tau SUVR is associated with lower (better) ADAS-Cog 13 scores.",
  "O4": "Higher (worse) ADAS-Cog 13 scores are associated with higher parahippocampal tau SUVR.",
  "O5": "In line with earlier work, these data indicate that higher parahippocampal tau SUVR is associated with higher (worse) ADAS-Cog 13 scores."},
 "P072": {
  "O1": "Higher lateral occipital tau SUVR predicts a lower likelihood of remaining free of progression to a worse clinical diagnosis.",
  "O3": "Lower lateral occipital tau SUVR predicts remaining free of progression to a worse clinical diagnosis.",
  "O5": "Although these findings need replication, higher lateral occipital tau SUVR appears to predict progression to a worse clinical diagnosis.",
  "O6": "People with more tau in the lateral occipital cortex on PET are more likely to move on to a more severe diagnosis later."},
 "P073": {
  "O2": "Greater hippocampal atrophy (a lower hippocampal-to-intracranial volume ratio) is associated with progression to a worse diagnosis.",
  "O3": "A higher hippocampal-to-intracranial volume ratio is associated with remaining free of progression to a worse diagnosis.",
  "O5": "Consistent with prior reports, our data suggest that a lower hippocampal-to-intracranial volume ratio is associated with progression to a worse diagnosis.",
  "O6": "People whose hippocampus is small relative to their head size are more likely to move on to a more severe diagnosis later."},
 "P074": {
  "O1": "Lower isthmus cingulate FDG SUVR is associated with a lower likelihood of remaining free of progression to a worse clinical diagnosis.",
  "O4": "Progression to a worse clinical diagnosis is associated with lower isthmus cingulate FDG SUVR.",
  "O5": "Although causality cannot be established, lower isthmus cingulate FDG SUVR appears to be associated with progression to a worse clinical diagnosis.",
  "O6": "People whose isthmus cingulate takes up less sugar on FDG PET are more likely to move on to a more severe diagnosis later."},
 "P075": {
  "O1": "Higher temporal meta-ROI tau PET SUVR is associated with poorer MMSE performance.",
  "O3": "Lower temporal meta-ROI tau PET SUVR is associated with higher MMSE scores.",
  "O5": "As expected, higher temporal meta-ROI tau PET SUVR appears to be associated with lower MMSE scores.",
  "O6": "People with more tau in the temporal meta-ROI on PET tend to score lower on the MMSE."},
 "P076": {
  "O1": "Lower precuneus FDG SUVR is associated with a lower likelihood of being free of a dementia diagnosis.",
  "O2": "Precuneus hypometabolism on FDG PET is associated with a diagnosis of dementia.",
  "O3": "Higher precuneus FDG SUVR is associated with not having a diagnosis of dementia.",
  "O5": "Consistent with prior reports, our data suggest that lower precuneus FDG SUVR is associated with a diagnosis of dementia."},
 "P077": {
  "O1": "Higher isthmus cingulate amyloid SUVR is associated with less preserved cognitive performance on the ADAS-Cog 13.",
  "O4": "Worse ADAS-Cog 13 scores are associated with higher isthmus cingulate amyloid SUVR.",
  "O5": "Taken together with previous imaging studies, our findings suggest that higher isthmus cingulate amyloid SUVR is associated with worse ADAS-Cog 13 scores.",
  "O6": "People with more amyloid in the isthmus cingulate on PET tend to do worse on the ADAS-Cog 13 memory and thinking test."},
 "P078": {
  "O1": "Higher precuneus tau SUVR is associated with poorer preservation of MMSE scores over time.",
  "O3": "Lower precuneus tau SUVR is associated with slower MMSE decline.",
  "O4": "Faster MMSE decline is associated with higher precuneus tau SUVR.",
  "O6": "People with more tau in the precuneus on PET tend to lose MMSE points faster over time."},
 "P079": {
  "O1": "Higher precuneus amyloid SUVR predicts a lower likelihood of remaining free of progression to a worse clinical diagnosis.",
  "O3": "Lower precuneus amyloid SUVR predicts remaining free of progression to a worse clinical diagnosis.",
  "O4": "Progression to a worse clinical diagnosis is predicted by higher precuneus amyloid SUVR.",
  "O5": "Although these findings need replication, higher precuneus amyloid SUVR appears to predict progression to a worse clinical diagnosis."},
 "P080": {
  "O1": "Lower FDG meta-ROI SUVR predicts a steeper yearly rise in ADAS-Cog 13 scores.",
  "O2": "Hypometabolism in the FDG meta-ROI predicts faster ADAS-Cog 13 decline.",
  "O4": "Faster ADAS-Cog 13 decline is predicted by lower FDG meta-ROI SUVR.",
  "O5": "Consistent with prior reports, our data suggest that lower FDG meta-ROI SUVR predicts faster ADAS-Cog 13 decline."},
}


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    S = {r["src_id"]: r for r in map(__import__("json").loads, open(ROOT / "para/sources.jsonl"))}
    assert set(P) == set(S), "source mismatch"
    rows, jac = [], {}
    for sid, r in S.items():
        assert sorted(P[sid]) == r["ops"], f"{sid}: operators {sorted(P[sid])} != assigned {r['ops']}"
        for op, text in sorted(P[sid].items()):
            j = len(toks(text) & toks(r["claim"])) / len(toks(text) | toks(r["claim"]))
            jac.setdefault(op, []).append(j)
            rows.append(dict(para_id=f"{sid}_{op}", src_id=sid, op=op, text=text, source=r["claim"], jaccard=round(j, 3)))
    with open(ROOT / "para/paraphrases.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    allj = [x["jaccard"] for x in rows]
    print(f"{len(rows)} paraphrases; token Jaccard with source: median {st.median(allj):.2f}, IQR "
          f"{st.quantiles(allj, n=4)[0]:.2f}-{st.quantiles(allj, n=4)[2]:.2f}, max {max(allj):.2f}")
    print("by operator:", {op: (len(v), round(st.median(v), 2)) for op, v in sorted(jac.items())})
    print("identical to source:", sum(x["text"] == x["source"] for x in rows))


if __name__ == "__main__":
    main()
