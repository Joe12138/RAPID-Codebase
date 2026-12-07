# Source attribution

RAPID's Frenet and adaptive route-prototype components were extracted from the project development checkout. Source notices from those files are retained.

The bundled runtime in `src/rapid/_runtime/` is adapted from the project’s OptTrajDiff-based Frenet implementation. It includes the QCNet backbone, graph and attention utilities, the joint denoiser, and AV2 data loading. The adapted files retain the source copyright and license headers where present.

- [OptTrajDiff](https://github.com/YixiaoWang7/OptTrajDiff) provides the optimal-prior diffusion foundation.
- [QCNet](https://github.com/ZikangZhou/QCNet) provides the scene encoding and forecasting backbone under the [Apache License 2.0](LICENSES/Apache-2.0.txt).

The Apache license text accompanies source files with the corresponding upstream notices. The RAPID contributions are licensed under [Apache-2.0](LICENSE).
