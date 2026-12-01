# Sources and third-party notices

The photographs, calibrations and structured-light scans come from the DTU Robot Image Data collection. The dataset is distributed as citeware. Cite Rasmus Jensen, Anders Dahl, George Vogiatzis, Engin Tola and Henrik Aanæs, “Large Scale Multi-view Stereopsis Evaluation,” CVPR 2014. [Dataset](https://roboimagedata.compute.dtu.dk/?page_id=36) · [Original distribution README](DTU-README.txt)

The reconstruction backend is Inria and MPII’s Gaussian Splatting implementation at revision `54c035f7834b564019656c3e3fcc3646292f727d`. Training-driver code derived from that release is subject to its noncommercial research and evaluation license. [Upstream revision](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) · [Complete license](Graphdeco-Gaussian-Splatting-LICENSE.md)

The published preprocessing comparator uses Jisu Shin and colleagues’ CHROMA at revision `8e0e6a33ab2ef7c28c7dbfe539eb24770a6406d3`. Obtain its model checkpoint from the authors. The original code and its dependencies have separate terms. [Upstream revision](https://github.com/jsshin98/CHROMA/tree/8e0e6a33ab2ef7c28c7dbfe539eb24770a6406d3) · [Original license](CHROMA/LICENSE) · [Upstream dependency notices](CHROMA/THIRD_PARTY_LICENSES.md) · [Inference and checkpoint instructions](../outputs/published_comparison/chroma_reproduction.md)

The geometry evaluation uses object silhouettes and source camera matrices from the Gaussian Surfels DTU mirror and historical teammate copies on the original two comparison objects. The project records the source revisions, camera registration and role of these silhouettes in held-out evaluation. [Source mirror](https://huggingface.co/datasets/turandai/gaussian-surfels-dtu/tree/70ec15cd824556d17493e1c18e7e6c8b79f3ad94) · [Study provenance](../outputs/scene_expansion/DATA.md)

RoMa correspondence and DINO backbone weights are retrieved from their upstream releases. The pilot reproduction instructions record the install commands and weight sources. [Pilot environment and sources](../outputs/research/README.md)
