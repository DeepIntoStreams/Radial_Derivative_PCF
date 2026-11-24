# Third-party attribution

The PCFD, OPCFD and RPCFD models, their initialization and matrix exponential
helpers in `models/_projections.py`, the development product in
`models/_development.py`, and the train–freeze–permutation-test workflow were
adapted from the official implementation of:

> Li, Lyu, Ni and Tao, *Restricted Path Characteristic Function Determines
> the Law of Stochastic Processes*, arXiv:2404.18661.

Reference implementation: <https://github.com/DeepIntoStreams/UnitaryDevInversion>

The baseline mathematical implementation follows revision
`964482b119a2ac682f4b698362b398c5613b4387`.

That repository is distributed under the following MIT License.

---

MIT License

Copyright (c) 2024 DeepIntoStreams

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
