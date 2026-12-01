---
title: "Reproduction and Preliminary Evaluation of VIP5: Towards Multimodal Foundation Models for Recommendation"
author: "Ali BABADOUSTSANI"
affiliation: "AI and Data Engineering / Engineering Faculty, ATATÜRK University"
email: "ali.babadust@gmail.com"
---

---
abstract: |
  Multimodal recommendation systems aim to improve recommendation
  quality by combining user interaction histories with additional
  information, such as textual descriptions and item images. This
  project focuses on reproducing VIP5, a multimodal foundation model for
  recommendation that integrates visual, textual, and personalization
  information through multimodal personalized prompts and
  parameter-efficient adapter tuning. The implementation is based on the
  original VIP5 repository and uses the Toys dataset with pre-extracted
  ViT-B/32 image features. The development process included environment
  configuration, code inspection, compatibility modifications for the
  installed Transformers library, and adaptation of the training
  configuration for single-GPU execution. A preliminary training run was
  completed successfully for one epoch, and a model checkpoint was
  saved. The experiment reported a total training loss of 2.034, with
  approximately 4.37% of the model parameters marked as trainable.
  However, validation was skipped during this initial epoch; therefore,
  recommendation performance has not yet been quantitatively evaluated.
  These results demonstrate the initial operational status of the
  implementation, while further training and validation are required to
  assess its recommendation effectiveness.
author:
- |
    
  ali.babadust@gmail.com
title: "Reproduction and Preliminary Evaluation of VIP5: Towards
  Multimodal Foundation Models for Recommendation"
---

<div class="IEEEkeywords">

Recommender Systems, Multimodal Recommendation, VIP5, Visual Features,
Parameter-Efficient Fine-Tuning, Model Reproduction.

</div>

# Introduction

Recommender systems play an important role in helping users discover
relevant items from large collections of products and services. They are
widely used in applications such as e-commerce, online streaming
platforms, and social media. Traditional recommendation methods mainly
rely on user-item interaction histories to learn user preferences and
predict future interests. However, interaction data alone may not
provide sufficient information about the characteristics of items,
particularly when interaction histories are limited.

Multimodal recommendation addresses this limitation by incorporating
additional sources of information, such as textual descriptions and
visual features of items. For example, product images can provide
information about an item’s appearance, while textual descriptions can
represent its attributes and characteristics. Combining these modalities
with user interaction histories can provide richer representations of
items and potentially improve recommendation quality.

Recent advances in pre-trained language models have created new
opportunities for developing recommendation systems. VIP5, introduced by
Geng et al. , is a multimodal foundation model for recommendation that
integrates visual, textual, and personalization information through
multimodal personalized prompts. It uses a T5-based architecture and
parameter-efficient adapter tuning to support multiple
recommendation-related tasks, including sequential recommendation,
direct recommendation, and explanation generation.

The main objective of this project is to reproduce the VIP5 model using
its publicly available implementation and evaluate its functionality and
recommendation performance. The reproduction focuses on the Toys dataset
and pre-extracted ViT-B/32 visual features. The implementation is
configured to run on a single GPU, and preliminary training has been
completed to verify that the training pipeline operates successfully.
Further experiments are required to evaluate recommendation performance
using quantitative metrics.

The main contributions of this project are as follows:

- Setting up the software and hardware environment required to run the
  VIP5 implementation.

- Inspecting the original training pipeline, data preparation process,
  and multimodal model architecture.

- Adapting the implementation to the installed Transformers library
  version.

- Configuring the training process for single-GPU execution and
  conducting a preliminary training experiment.

- Reporting the initial training results and identifying the remaining
  steps required for a complete evaluation.

# Related Work

Early recommender systems primarily relied on collaborative filtering,
which uses user-item interaction patterns to identify users with similar
preferences or items with similar audiences. Although collaborative
filtering has been widely used, its effectiveness can be limited by data
sparsity and the cold-start problem, particularly when users or items
have insufficient interaction histories.

To address these limitations, researchers have explored content-based
and multimodal recommendation methods. Content-based approaches use item
attributes, such as textual descriptions, to represent items and
estimate their relevance to users. Multimodal methods extend this idea
by incorporating different types of item information, including images
and text. Visual features can capture appearance-related
characteristics, while textual features provide semantic information.
Combining these modalities with interaction data allows recommendation
models to build richer item representations.

Another relevant research direction involves pre-trained language
models. Models based on the Transformer architecture have demonstrated
strong capabilities in understanding and generating natural language.
T5, introduced by Raffel et al. , formulates various language tasks as
text-to-text problems. This architecture provides a flexible foundation
for adapting language models to recommendation tasks.

VIP5, proposed by Geng et al. , builds on this direction by integrating
multimodal item information and user personalization into a unified
recommendation framework. It employs multimodal personalized prompts and
adapter-based tuning to support sequential recommendation, direct
recommendation, and explanation generation. Unlike approaches that focus
only on interaction data or a single content modality, VIP5 aims to
combine visual, textual, and behavioral information within a shared
framework.

# Proposed Work

This project aims to reproduce the VIP5 framework using the original
implementation provided by the authors. The reproduction process focuses
on configuring the experimental environment, understanding the model
architecture, adapting the training configuration, and verifying the
execution of the training pipeline.

## Model Architecture

VIP5 is built upon the T5 architecture and extends it to incorporate
multimodal information for recommendation. The framework combines
textual information, visual item features, and user interaction
histories through multimodal personalized prompts.

Visual features are projected into the model’s embedding space and
integrated with textual representations. The model also employs adapter
modules to enable parameter-efficient fine-tuning. Instead of updating
all parameters of the pre-trained model, the implementation updates a
smaller set of trainable parameters.

VIP5 supports three main tasks: sequential recommendation, direct
recommendation, and explanation generation. These tasks are incorporated
into a shared framework, allowing the model to learn
recommendation-related and natural-language generation objectives.

## Dataset and Data Preparation

The Toys dataset is used as the initial experimental dataset in this
reproduction project. It contains user-item interaction information that
provides the behavioral foundation for recommendation. Such interaction
histories are important because they allow the model to learn patterns
in user preferences and item sequences.

In addition to interaction data, VIP5 uses visual information extracted
from item images. Rather than processing raw images during every
training step, the reproduction uses pre-extracted visual feature files.
These features provide numerical representations of item images and are
loaded when preparing the model inputs.

The data preparation process therefore involves two complementary
sources of information: user-item interactions and visual item
representations. Interaction information describes how users engage with
items, while visual features provide additional information about item
appearance. These sources are integrated by the model during training to
support multimodal recommendation.

Using pre-extracted visual features also separates image feature
extraction from the main model training process. This makes the training
pipeline more practical because the visual representations can be loaded
directly instead of repeatedly running an image encoder over the
original images.

## Multimodal Representation and Information Integration

An important component of VIP5 is its ability to represent visual and
textual information within a unified model architecture. The visual
features extracted from item images are not directly treated as ordinary
text tokens. Instead, they are passed through a visual embedding module
that projects the original image features into the hidden representation
space of the T5 model.

In the preliminary implementation, the ViT-B/32 image features have an
original dimensionality of 512. The visual embedding module transforms
these features into representations compatible with the model’s hidden
dimension. Each visual feature is represented using two visual tokens,
allowing the model to incorporate visual information into its input
sequence.

The JointEncoder is responsible for integrating these visual
representations with textual input embeddings. It identifies visual
positions in the input sequence and replaces the corresponding
placeholder representations with the projected visual embeddings.
Category embeddings are also used to distinguish textual and visual
information. Through this process, the model can process multimodal
input representations within a shared encoder.

This integration enables VIP5 to use both the semantic information
contained in text and the visual characteristics of items when learning
personalized representations. The resulting representations are then
used by the model to perform its recommendation-related generation
tasks.

## Parameter-Efficient Fine-Tuning

VIP5 uses adapter-based tuning to reduce the number of model parameters
that need to be updated during training. This approach is particularly
relevant when adapting a large pre-trained language model to downstream
tasks under limited computational resources.

In the reproduction implementation, adapter modules are incorporated
into the model architecture. The training configuration also determines
which parameters are trainable and which remain frozen. This allows the
model to retain most of its pre-trained parameters while updating a
smaller subset for recommendation tasks.

During the preliminary experiment, 2,788,736 parameters out of
63,797,120 total parameters were marked as trainable. This corresponds
to approximately 4.37% of the model parameters.

## Recommendation Tasks Supported by VIP5

VIP5 is designed to support multiple recommendation-related tasks within
a unified framework. Instead of training a separate model for each task,
it uses a shared multimodal architecture to learn from different types
of supervision.

The first task is sequential recommendation, which aims to predict a
user’s next interaction based on previously observed items. The user’s
interaction history provides behavioral information that helps the model
identify potential interests and predict the next relevant item.

The second task is direct recommendation. In this task, the model
generates a recommendation directly based on the information provided in
the input prompt. This task complements sequential recommendation by
allowing the model to produce recommendation outputs through a different
prediction setting.

The third task is explanation generation. In addition to generating
recommendations, the model is trained to produce natural-language
explanations associated with recommendation decisions. This task
introduces an additional language-generation objective and provides
information about the reasons behind recommendations.

These tasks are incorporated into the training process through their
corresponding loss components. In the implemented training pipeline,
sequential loss, direct loss, and explanation loss are calculated as
part of the overall training objective. This multi-task learning
strategy allows the model to learn recommendation behavior and
explanation generation within the same framework.

## Implementation and Environment Setup

The implementation is based on the publicly available VIP5 repository.
The experiments use the Toys category of the dataset and pre-extracted
visual features generated using the ViT-B/32 image encoder. Each visual
feature has a dimensionality of 512.

The development environment uses Python 3.9.25 and PyTorch 1.12.1 with
CUDA support, running on an NVIDIA RTX 3090 GPU. The installed
Transformers version is 4.20.1.

During implementation, a compatibility issue related to the installed
Transformers library was identified in the model code. The original
implementation contained references to T5 feed-forward classes that were
not available under the same names in the installed library version. The
relevant imports and class references were adapted to the corresponding
classes available in Transformers 4.20.1. These modifications were
intended to maintain compatibility without changing the overall VIP5
architecture.

## Training Configuration

The original training configuration was designed for multi-GPU
execution. For the preliminary reproduction experiment, the training
script was configured to support single-GPU execution.

An initial attempt using a batch size of 36 resulted in a CUDA
out-of-memory error. Therefore, the batch size was reduced to 10 to fit
the available GPU memory.

The preliminary experiment was configured to run for one epoch using the
Toys dataset and ViT-B/32 visual features. This experiment was intended
to verify the functionality of the training pipeline and generate an
initial model checkpoint.

## Implementation Challenges and Solutions

Several implementation challenges were encountered during the
reproduction process.

The first challenge was related to software compatibility. The original
model implementation contained references to T5 feed-forward classes
that were not available under the same names in the installed
Transformers version. To resolve this issue, the relevant imports and
class references were adapted to the corresponding classes available in
Transformers 4.20.1. The purpose of this modification was to make the
implementation compatible with the installed software environment while
preserving the intended feed-forward layer behavior.

The second challenge involved GPU memory limitations. The original
training configuration used a batch size of 36, which exceeded the
available GPU memory during the initial execution attempt. This resulted
in a CUDA out-of-memory error. The batch size was subsequently reduced
to 10, allowing the model to complete one training epoch on the NVIDIA
RTX 3090 GPU.

Another practical consideration was experiment management. Dataset
files, pre-extracted visual features, model checkpoints, and training
logs were kept separate from the source code repository. A Git ignore
configuration was added to prevent large data files and generated
training outputs from being included in version control. In addition,
the implementation changes were committed and pushed to a personal
GitHub fork, providing a record of the reproduction modifications.

These solutions helped establish a reproducible development environment
and made it possible to proceed with preliminary single-GPU training.
Further testing is still required to verify the stability of longer
training runs and the consistency of the experimental results.

# Experimental Results

A preliminary experiment was conducted using the Toys dataset and
ViT-B/32 visual features on a single NVIDIA RTX 3090 GPU. The training
configuration was set to one epoch with a batch size of 10. A batch size
of 36, as used in the original configuration, resulted in a CUDA
out-of-memory error. Reducing the batch size to 10 allowed the training
process to complete successfully.

## Experimental Setup

The main configuration of the preliminary experiment is summarized in
Table <a href="#tab:setup" data-reference-type="ref"
data-reference="tab:setup">1</a>.

<div id="tab:setup">

| **Parameter**            | **Value**       |
|:-------------------------|:----------------|
| Dataset                  | Toys            |
| Visual Feature Extractor | ViT-B/32        |
| Visual Feature Dimension | 512             |
| GPU                      | NVIDIA RTX 3090 |
| Python Version           | 3.9.25          |
| PyTorch Version          | 1.12.1+cu116    |
| Transformers Version     | 4.20.1          |
| Batch Size               | 10              |
| Training Epochs          | 1               |

Experimental Setup

</div>

## Preliminary Training Results

The model completed one training epoch and reported a total training
loss of 2.034. The individual loss values for the three tasks are
presented in Table <a href="#tab:losses" data-reference-type="ref"
data-reference="tab:losses">2</a>.

<div id="tab:losses">

| **Loss Component**             | **Value** |
|:-------------------------------|:---------:|
| Sequential Recommendation Loss |   2.349   |
| Direct Recommendation Loss     |   1.085   |
| Explanation Generation Loss    |   3.534   |
| Reported Total Training Loss   |   2.034   |

Preliminary Training Losses

</div>

The reported total training loss is presented separately from the
individual task losses. It should not be interpreted as their simple
arithmetic sum, since the individual values and the reported total may
be calculated or aggregated differently by the training implementation.

Approximately 4.37% of the model parameters were marked as trainable.
Specifically, 2,788,736 parameters out of 63,797,120 total parameters
were trainable. This result is consistent with the parameter-efficient
tuning strategy used in VIP5.

A model checkpoint of approximately 244 MB was successfully saved after
training. This confirms that the training process reached the
checkpoint-saving stage.

However, validation was skipped during this initial epoch because the
implementation performs validation only after the first four epochs.
Consequently, recommendation metrics such as Recall@K and NDCG@K are not
yet available. The current results confirm that the training pipeline
can execute and produce a checkpoint, but further training and
validation are necessary to evaluate recommendation performance.

## Analysis of Preliminary Training Results

The preliminary training experiment provides an initial indication that
the reproduced VIP5 implementation can execute its main training
procedure on a single GPU. The successful completion of one epoch
demonstrates that the dataset loading process, multimodal input
preparation, model forward computation, loss calculation, and parameter
optimization can operate together without interruption.

The reported total training loss of 2.034 provides an initial
observation of the training process. The three individual components
have different values: sequential recommendation loss is 2.349, direct
recommendation loss is 1.085, and explanation generation loss is 3.534.
These values reflect the training behavior of the three tasks during the
preliminary experiment. However, their magnitudes should not be
interpreted as a direct comparison of task performance because the tasks
have different objectives and potentially different loss scales.

The trainable parameter ratio is another relevant observation. Out of
63,797,120 total parameters, 2,788,736 parameters were marked as
trainable, corresponding to approximately 4.37%. This indicates that
only a relatively small portion of the model parameters was updated
during training, consistent with the parameter-efficient tuning strategy
used by VIP5.

The experiment also revealed a practical hardware limitation. The
original batch size of 36 caused a CUDA out-of-memory error on the
available GPU. Reducing the batch size to 10 allowed the experiment to
complete successfully. This adjustment made single-GPU execution
possible, although it also means that the experimental configuration
differs from the original setup.

Overall, these findings confirm the operational status of the
preliminary implementation. Nevertheless, one training epoch and the
absence of validation results are insufficient to establish
recommendation effectiveness or reproduce the performance reported in
the original paper.

## Limitations

The current experiment has several limitations. First, training was
conducted for only one epoch, which is insufficient to determine whether
the model has converged. Second, validation was not performed during
this run, so recommendation metrics such as Recall@K and NDCG@K could
not be calculated.

Third, the batch size was reduced from the original value of 36 to 10
because of GPU memory limitations. This difference should be considered
when comparing the current experiment with the original VIP5
configuration.

Therefore, the current results should be regarded as a preliminary
verification of the implementation and training pipeline rather than a
complete reproduction of the original experimental results.

# Conclusion

This project presents the initial reproduction of VIP5, a multimodal
foundation model for recommendation. The work has focused on
understanding the original implementation, configuring the software and
hardware environment, adapting the code to the installed Transformers
library, and preparing the training pipeline for single-GPU execution.

A preliminary experiment was successfully completed using the Toys
dataset and ViT-B/32 visual features. The model completed one training
epoch, reported a total training loss of 2.034, and generated a model
checkpoint. Furthermore, approximately 4.37% of the model parameters
were marked as trainable, reflecting the parameter-efficient tuning
strategy used in VIP5.

Although these results confirm that the initial training pipeline is
operational, recommendation performance has not yet been evaluated
because validation was skipped during the preliminary run. Thus, the
current experiment does not establish that the reproduced model achieves
the recommendation performance reported in the original paper.

Future work will focus on extending the training process beyond the
initial epoch, conducting validation and testing, and evaluating
recommendation quality using metrics such as Recall@K and Normalized
Discounted Cumulative Gain (NDCG@K). The obtained results will also be
compared with those reported in the original VIP5 paper under comparable
experimental settings. These steps are necessary to assess the
effectiveness of the reproduction and identify any differences from the
original implementation.

<div class="thebibliography">

00

S. Geng et al., “VIP5: Towards multimodal foundation models for
recommendation,” in *Findings of the Association for Computational
Linguistics: EMNLP 2023*, 2023, pp. 9606–9620.

C. Raffel et al., “Exploring the limits of transfer learning with a
unified text-to-text transformer,” *Journal of Machine Learning
Research*, vol. 21, no. 140, pp. 1–67, 2020.

S. Geng et al., “Recommendation as language processing (RLP): A unified
pretrain, personalized prompt & predict paradigm (P5),” in *Proceedings
of the 16th ACM Conference on Recommender Systems*, 2022, pp. 299–315.

</div>
