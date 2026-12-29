# Attribution and sources

## MatrAIx

kr-persona uses [MatrAIx](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B) at commit `3633d8d`. It loads the graph (`persona/synthesis/graph/full_dag.json`), attribute definitions (`dimensions.json`), sampler and templates from the upstream checkout. The files below adapt that material for kr-persona.

- `krpersona/render/dimensions_kr.json` copies the upstream dimensions, changes one label and adds 25 attributes.
- `krpersona/render/templating.patch` changes one import in the upstream `templating.py` module.
- `krpersona/rules/catalogs/*.json` and `docs/tables/attributes.csv` contain derived identifiers, labels, categories, descriptions and values.
- `krpersona/matraix/sampler.py` adapts the upstream sampling calculations. See Section 7.2 of the [technical report](docs/kr-persona.pdf).

The following license applies to MatrAIx.

```
MIT License

Copyright (c) 2026 MatrAIx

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
```

Please use the upstream citation for MatrAIx.

```bibtex
@article{li2026matraix,
  title         = {MatrAIx: Simulating the World with 8.3 Billion Persona Agents},
  author        = {Li, Xiaomin and Hao, Yuexing and Hou, Jianheng and Huang, Jintao
                   and Wen, Qianfeng and Huang, Shirley and Liu, Yifan and Liu, Xiaoyi
                   and Fan, Yilan and Wang, Yijun and others},
  year          = {2026},
  eprint        = {2608.04205},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2608.04205}
}
```

## Data providers

The project does not distribute source microdata. Obtain each dataset from its provider under the applicable terms. Chapter 3 of the [technical report](docs/kr-persona.pdf) lists the releases and providers. The project authors are responsible for the interpretations and any errors. Results are project estimates, independent of the providers’ official statistics.

| Dataset | Provider |
|---|---|
| 2020 Population and Housing Census, 2% public-use sample | Statistics Korea, Microdata Integrated Service (MDIS) |
| Korea National Health and Nutrition Examination Survey 2022 (cycle IX, year 1) | Korea Disease Control and Prevention Agency |
| Survey of Household Finances and Living Conditions 2025 | Statistics Korea, Bank of Korea and Financial Supervisory Service, via MDIS |
| Local Area Labour Force Survey, first half of 2025, types A and B | Statistics Korea, via MDIS |
| Korean General Social Survey (KGSS), cumulative 2003–2025 file | Survey Research Center, Academy of East Asian Studies, Sungkyunkwan University |
| Korean Longitudinal Study of Aging (KLoSA), wave 10 | Korea Employment Information Service |
| OECD BFI-2-S aggregate tables (PIAAC cycle 2) | OECD |

## References

- Choi, J., Kim, N., Zhang, B., Park, S. W., Cho, S., Sohn, Y. W., Soto, C. J., & John, O. P. (2026). The Big Five Inventory-2 in Korea: Validation and cross-cultural comparisons with the U.S. and Chinese versions. *Assessment*, 33(5), 866–889. https://doi.org/10.1177/10731911251357466
- Jang, Seungmin (장승민). Development and validation of the Korean IPIP-NEO-300 and short IPIP-NEO scales. Final report for the 2017 Mid-Career Researcher Program, project 2017S1A5A2A01027581. Department of Psychology, Sungkyunkwan University. Original title and citation in Korean follow. 한국판 IPIP-NEO-300 및 단축형 IPIP-NEO 척도의 개발 및 타당화. 2017년 선정 중견연구자지원사업 결과보고서(과제번호 2017S1A5A2A01027581). 성균관대학교 심리학과.
- Davenport, R. A., Krug, I., Rickerby, N., Dang, P. L., Forte, E., & Kiropoulos, L. (2024). Personality and cognitive factors implicated in depression and anxiety in multiple sclerosis: A systematic review and meta-analysis. *Journal of Affective Disorders Reports*, 17, 100832. https://doi.org/10.1016/j.jadr.2024.100832
- Gosling, S. D., Rentfrow, P. J., & Swann, W. B., Jr. (2003). A very brief measure of the Big-Five personality domains. *Journal of Research in Personality*, 37(6), 504–528.
- Parks-Leduc, L., Feldman, G., & Bardi, A. (2015). Personality traits and personal values: A meta-analysis. *Personality and Social Psychology Review*, 19(1), 3–29.

See Section 3.10 and the bibliography of the [technical report](docs/kr-persona.pdf) for complete references, parameter values and applications.
