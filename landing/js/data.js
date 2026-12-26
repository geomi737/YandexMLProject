// Данные исследования «Цветы в букете»
window.RESEARCH_DATA = {
  "meta": {
    "totalCrops": 3431,
    "totalBouquets": 1331,
    "numClasses": 30,
    "testCrops": 676,
    "stdCrops": 1427,
    "stdBouquets": 351,
    "newCrops": 2004,
    "newBouquets": 980,
    "starterEpoch": 58,
    "starterBa": 45.5,
    "imbalanceRatio": 8.0,
    "objectTypes": {
      "flower": 1694,
      "inflorescence": 1094,
      "foliage": 205,
      "bud": 162,
      "other": 150,
      "bract": 126
    },
    "mixedCount": 3181,
    "monoCount": 250
  },
  "classes": [
    {
      "id": 0,
      "slug": "alstroemeria",
      "name": "Альстромерия",
      "track": "core15",
      "count": 101,
      "stdCount": 38,
      "newCount": 63,
      "recNoPseudo": 72.3,
      "recPseudo": 71.3,
      "recNoPrior": 72.3,
      "recFinal": 74.3,
      "recStd": 57.9,
      "recNew": 84.1,
      "priorDelta": 2.0,
      "pseudoDelta": -1.0,
      "topConf": {
        "target": 17,
        "label": "Лилия",
        "count": 5
      }
    },
    {
      "id": 1,
      "slug": "antirrhinum",
      "name": "Антирринум",
      "track": "core15",
      "count": 90,
      "stdCount": 34,
      "newCount": 56,
      "recNoPseudo": 76.7,
      "recPseudo": 77.8,
      "recNoPrior": 76.7,
      "recFinal": 77.8,
      "recStd": 47.1,
      "recNew": 96.4,
      "priorDelta": 1.1,
      "pseudoDelta": 1.1,
      "topConf": {
        "target": 14,
        "label": "Тюльпан",
        "count": 3
      }
    },
    {
      "id": 2,
      "slug": "chrysanthemum",
      "name": "Хризантема",
      "track": "core15",
      "count": 213,
      "stdCount": 97,
      "newCount": 116,
      "recNoPseudo": 71.4,
      "recPseudo": 75.6,
      "recNoPrior": 82.6,
      "recFinal": 75.6,
      "recStd": 69.1,
      "recNew": 81.0,
      "priorDelta": -7.0,
      "pseudoDelta": 4.2,
      "topConf": {
        "target": 22,
        "label": "Краспедия",
        "count": 13
      }
    },
    {
      "id": 3,
      "slug": "dahlia",
      "name": "Георгин",
      "track": "core15",
      "count": 99,
      "stdCount": 43,
      "newCount": 56,
      "recNoPseudo": 82.8,
      "recPseudo": 90.9,
      "recNoPrior": 82.8,
      "recFinal": 88.9,
      "recStd": 79.1,
      "recNew": 96.4,
      "priorDelta": 6.1,
      "pseudoDelta": 8.1,
      "topConf": {
        "target": 2,
        "label": "Хризантема",
        "count": 6
      }
    },
    {
      "id": 4,
      "slug": "dianthus",
      "name": "Гвоздика",
      "track": "core15",
      "count": 243,
      "stdCount": 110,
      "newCount": 133,
      "recNoPseudo": 74.1,
      "recPseudo": 80.7,
      "recNoPrior": 84.0,
      "recFinal": 79.8,
      "recStd": 75.5,
      "recNew": 83.5,
      "priorDelta": -4.2,
      "pseudoDelta": 6.6,
      "topConf": {
        "target": 6,
        "label": "Эустома",
        "count": 10
      }
    },
    {
      "id": 5,
      "slug": "eucalyptus",
      "name": "Эвкалипт",
      "track": "core15",
      "count": 204,
      "stdCount": 106,
      "newCount": 98,
      "recNoPseudo": 86.3,
      "recPseudo": 88.2,
      "recNoPrior": 90.7,
      "recFinal": 88.2,
      "recStd": 84.0,
      "recNew": 92.9,
      "priorDelta": -2.5,
      "pseudoDelta": 1.9,
      "topConf": {
        "target": 21,
        "label": "Хлопок",
        "count": 3
      }
    },
    {
      "id": 6,
      "slug": "eustoma",
      "name": "Эустома",
      "track": "core15",
      "count": 186,
      "stdCount": 87,
      "newCount": 99,
      "recNoPseudo": 67.2,
      "recPseudo": 66.7,
      "recNoPrior": 70.4,
      "recFinal": 67.7,
      "recStd": 67.8,
      "recNew": 67.7,
      "priorDelta": -2.7,
      "pseudoDelta": -0.5,
      "topConf": {
        "target": 4,
        "label": "Гвоздика",
        "count": 12
      }
    },
    {
      "id": 7,
      "slug": "hydrangea",
      "name": "Гортензия",
      "track": "core15",
      "count": 143,
      "stdCount": 58,
      "newCount": 85,
      "recNoPseudo": 79.7,
      "recPseudo": 81.1,
      "recNoPrior": 83.2,
      "recFinal": 83.9,
      "recStd": 74.1,
      "recNew": 90.6,
      "priorDelta": 0.7,
      "pseudoDelta": 1.4,
      "topConf": {
        "target": 4,
        "label": "Гвоздика",
        "count": 5
      }
    },
    {
      "id": 8,
      "slug": "lagurus",
      "name": "Лагурус",
      "track": "core15",
      "count": 79,
      "stdCount": 44,
      "newCount": 35,
      "recNoPseudo": 86.1,
      "recPseudo": 86.1,
      "recNoPrior": 88.6,
      "recFinal": 89.9,
      "recStd": 90.9,
      "recNew": 88.6,
      "priorDelta": 1.3,
      "pseudoDelta": 0.0,
      "topConf": {
        "target": 21,
        "label": "Хлопок",
        "count": 3
      }
    },
    {
      "id": 9,
      "slug": "limonium",
      "name": "Лимониум",
      "track": "core15",
      "count": 72,
      "stdCount": 38,
      "newCount": 34,
      "recNoPseudo": 70.8,
      "recPseudo": 73.6,
      "recNoPrior": 75.0,
      "recFinal": 76.4,
      "recStd": 84.2,
      "recNew": 67.6,
      "priorDelta": 1.4,
      "pseudoDelta": 2.8,
      "topConf": {
        "target": 20,
        "label": "Гипсофила",
        "count": 7
      }
    },
    {
      "id": 10,
      "slug": "nerine",
      "name": "Нерине",
      "track": "core15",
      "count": 68,
      "stdCount": 22,
      "newCount": 46,
      "recNoPseudo": 91.2,
      "recPseudo": 89.7,
      "recNoPrior": 89.7,
      "recFinal": 91.2,
      "recStd": 86.4,
      "recNew": 93.5,
      "priorDelta": 1.5,
      "pseudoDelta": -1.5,
      "topConf": {
        "target": 25,
        "label": "Калла",
        "count": 2
      }
    },
    {
      "id": 11,
      "slug": "paeonia",
      "name": "Пион",
      "track": "core15",
      "count": 115,
      "stdCount": 32,
      "newCount": 83,
      "recNoPseudo": 68.7,
      "recPseudo": 73.0,
      "recNoPrior": 70.4,
      "recFinal": 74.8,
      "recStd": 53.1,
      "recNew": 83.1,
      "priorDelta": 4.4,
      "pseudoDelta": 4.3,
      "topConf": {
        "target": 4,
        "label": "Гвоздика",
        "count": 9
      }
    },
    {
      "id": 12,
      "slug": "ranunculus",
      "name": "Ранункулюс",
      "track": "core15",
      "count": 96,
      "stdCount": 31,
      "newCount": 65,
      "recNoPseudo": 76.0,
      "recPseudo": 76.0,
      "recNoPrior": 71.9,
      "recFinal": 77.1,
      "recStd": 58.1,
      "recNew": 86.2,
      "priorDelta": 5.2,
      "pseudoDelta": 0.0,
      "topConf": {
        "target": 13,
        "label": "Роза",
        "count": 11
      }
    },
    {
      "id": 13,
      "slug": "rosa",
      "name": "Роза",
      "track": "core15",
      "count": 465,
      "stdCount": 233,
      "newCount": 232,
      "recNoPseudo": 77.2,
      "recPseudo": 78.1,
      "recNoPrior": 86.0,
      "recFinal": 80.9,
      "recStd": 72.5,
      "recNew": 89.2,
      "priorDelta": -5.1,
      "pseudoDelta": 0.9,
      "topConf": {
        "target": 11,
        "label": "Пион",
        "count": 11
      }
    },
    {
      "id": 14,
      "slug": "tulipa",
      "name": "Тюльпан",
      "track": "core15",
      "count": 121,
      "stdCount": 36,
      "newCount": 85,
      "recNoPseudo": 73.6,
      "recPseudo": 73.6,
      "recNoPrior": 77.7,
      "recFinal": 76.9,
      "recStd": 66.7,
      "recNew": 81.2,
      "priorDelta": -0.8,
      "pseudoDelta": 0.0,
      "topConf": {
        "target": 6,
        "label": "Эустома",
        "count": 5
      }
    },
    {
      "id": 15,
      "slug": "gerbera",
      "name": "Гербера",
      "track": "extension15",
      "count": 112,
      "stdCount": 35,
      "newCount": 77,
      "recNoPseudo": 94.6,
      "recPseudo": 96.4,
      "recNoPrior": 96.4,
      "recFinal": 96.4,
      "recStd": 91.4,
      "recNew": 98.7,
      "priorDelta": 0.0,
      "pseudoDelta": 1.8,
      "topConf": {
        "target": 2,
        "label": "Хризантема",
        "count": 2
      }
    },
    {
      "id": 16,
      "slug": "helianthus",
      "name": "Подсолнух",
      "track": "extension15",
      "count": 69,
      "stdCount": 23,
      "newCount": 46,
      "recNoPseudo": 98.6,
      "recPseudo": 97.1,
      "recNoPrior": 94.2,
      "recFinal": 95.7,
      "recStd": 91.3,
      "recNew": 97.8,
      "priorDelta": 1.5,
      "pseudoDelta": -1.5,
      "topConf": {
        "target": 0,
        "label": "Альстромерия",
        "count": 1
      }
    },
    {
      "id": 17,
      "slug": "lilium",
      "name": "Лилия",
      "track": "extension15",
      "count": 94,
      "stdCount": 30,
      "newCount": 64,
      "recNoPseudo": 79.8,
      "recPseudo": 81.9,
      "recNoPrior": 84.0,
      "recFinal": 85.1,
      "recStd": 73.3,
      "recNew": 90.6,
      "priorDelta": 1.1,
      "pseudoDelta": 2.1,
      "topConf": {
        "target": 0,
        "label": "Альстромерия",
        "count": 4
      }
    },
    {
      "id": 18,
      "slug": "delphinium",
      "name": "Дельфиниум",
      "track": "extension15",
      "count": 88,
      "stdCount": 34,
      "newCount": 54,
      "recNoPseudo": 73.9,
      "recPseudo": 79.5,
      "recNoPrior": 80.7,
      "recFinal": 80.7,
      "recStd": 64.7,
      "recNew": 90.7,
      "priorDelta": 0.0,
      "pseudoDelta": 5.6,
      "topConf": {
        "target": 9,
        "label": "Лимониум",
        "count": 4
      }
    },
    {
      "id": 19,
      "slug": "matthiola",
      "name": "Маттиола",
      "track": "extension15",
      "count": 84,
      "stdCount": 30,
      "newCount": 54,
      "recNoPseudo": 72.6,
      "recPseudo": 75.0,
      "recNoPrior": 72.6,
      "recFinal": 75.0,
      "recStd": 50.0,
      "recNew": 88.9,
      "priorDelta": 2.4,
      "pseudoDelta": 2.4,
      "topConf": {
        "target": 18,
        "label": "Дельфиниум",
        "count": 4
      }
    },
    {
      "id": 20,
      "slug": "gypsophila",
      "name": "Гипсофила",
      "track": "extension15",
      "count": 72,
      "stdCount": 20,
      "newCount": 52,
      "recNoPseudo": 75.0,
      "recPseudo": 80.6,
      "recNoPrior": 73.6,
      "recFinal": 76.4,
      "recStd": 65.0,
      "recNew": 80.8,
      "priorDelta": 2.8,
      "pseudoDelta": 5.6,
      "topConf": {
        "target": 9,
        "label": "Лимониум",
        "count": 6
      }
    },
    {
      "id": 21,
      "slug": "gossypium",
      "name": "Хлопок",
      "track": "extension15",
      "count": 61,
      "stdCount": 28,
      "newCount": 33,
      "recNoPseudo": 91.8,
      "recPseudo": 95.1,
      "recNoPrior": 96.7,
      "recFinal": 98.4,
      "recStd": 100.0,
      "recNew": 97.0,
      "priorDelta": 1.7,
      "pseudoDelta": 3.3,
      "topConf": {
        "target": 8,
        "label": "Лагурус",
        "count": 1
      }
    },
    {
      "id": 22,
      "slug": "craspedia",
      "name": "Краспедия",
      "track": "extension15",
      "count": 66,
      "stdCount": 20,
      "newCount": 46,
      "recNoPseudo": 84.8,
      "recPseudo": 90.9,
      "recNoPrior": 84.8,
      "recFinal": 90.9,
      "recStd": 90.0,
      "recNew": 91.3,
      "priorDelta": 6.1,
      "pseudoDelta": 6.1,
      "topConf": {
        "target": 2,
        "label": "Хризантема",
        "count": 2
      }
    },
    {
      "id": 23,
      "slug": "protea",
      "name": "Протея",
      "track": "extension15",
      "count": 58,
      "stdCount": 23,
      "newCount": 35,
      "recNoPseudo": 87.9,
      "recPseudo": 87.9,
      "recNoPrior": 87.9,
      "recFinal": 93.1,
      "recStd": 91.3,
      "recNew": 94.3,
      "priorDelta": 5.2,
      "pseudoDelta": 0.0,
      "topConf": {
        "target": 16,
        "label": "Подсолнух",
        "count": 2
      }
    },
    {
      "id": 24,
      "slug": "anthurium",
      "name": "Антуриум",
      "track": "extension15",
      "count": 70,
      "stdCount": 37,
      "newCount": 33,
      "recNoPseudo": 78.6,
      "recPseudo": 81.4,
      "recNoPrior": 84.3,
      "recFinal": 85.7,
      "recStd": 86.5,
      "recNew": 84.8,
      "priorDelta": 1.4,
      "pseudoDelta": 2.8,
      "topConf": {
        "target": 25,
        "label": "Калла",
        "count": 3
      }
    },
    {
      "id": 25,
      "slug": "zantedeschia",
      "name": "Калла",
      "track": "extension15",
      "count": 68,
      "stdCount": 31,
      "newCount": 37,
      "recNoPseudo": 69.1,
      "recPseudo": 67.6,
      "recNoPrior": 64.7,
      "recFinal": 72.1,
      "recStd": 87.1,
      "recNew": 59.5,
      "priorDelta": 7.4,
      "pseudoDelta": -1.5,
      "topConf": {
        "target": 14,
        "label": "Тюльпан",
        "count": 6
      }
    },
    {
      "id": 26,
      "slug": "hypericum",
      "name": "Гиперикум",
      "track": "extension15",
      "count": 83,
      "stdCount": 33,
      "newCount": 50,
      "recNoPseudo": 90.4,
      "recPseudo": 94.0,
      "recNoPrior": 91.6,
      "recFinal": 94.0,
      "recStd": 87.9,
      "recNew": 98.0,
      "priorDelta": 2.4,
      "pseudoDelta": 3.6,
      "topConf": {
        "target": 1,
        "label": "Антирринум",
        "count": 2
      }
    },
    {
      "id": 27,
      "slug": "narcissus",
      "name": "Нарцисс",
      "track": "extension15",
      "count": 68,
      "stdCount": 29,
      "newCount": 39,
      "recNoPseudo": 75.0,
      "recPseudo": 80.9,
      "recNoPrior": 80.9,
      "recFinal": 82.4,
      "recStd": 75.9,
      "recNew": 87.2,
      "priorDelta": 1.5,
      "pseudoDelta": 5.9,
      "topConf": {
        "target": 14,
        "label": "Тюльпан",
        "count": 4
      }
    },
    {
      "id": 28,
      "slug": "anemone",
      "name": "Анемона",
      "track": "extension15",
      "count": 79,
      "stdCount": 22,
      "newCount": 57,
      "recNoPseudo": 89.9,
      "recPseudo": 91.1,
      "recNoPrior": 91.1,
      "recFinal": 91.1,
      "recStd": 68.2,
      "recNew": 100.0,
      "priorDelta": 0.0,
      "pseudoDelta": 1.2,
      "topConf": {
        "target": 2,
        "label": "Хризантема",
        "count": 1
      }
    },
    {
      "id": 29,
      "slug": "eryngium",
      "name": "Эрингиум",
      "track": "extension15",
      "count": 64,
      "stdCount": 23,
      "newCount": 41,
      "recNoPseudo": 93.8,
      "recPseudo": 95.3,
      "recNoPrior": 95.3,
      "recFinal": 95.3,
      "recStd": 87.0,
      "recNew": 100.0,
      "priorDelta": 0.0,
      "pseudoDelta": 1.5,
      "topConf": {
        "target": 8,
        "label": "Лагурус",
        "count": 2
      }
    }
  ],
  "ablations": [
    {
      "key": "pseudo",
      "label": "Псевдовырезки",
      "before": 80.32,
      "after": 82.57,
      "diff": 2.25,
      "lo": 1.11,
      "hi": 3.37,
      "fixed": 201,
      "broken": 123,
      "note": "Строго внутри обучающей части каждого фолда: 24 реальных + 4 псевдовырезки (вес потерь 0,2).",
      "significant": true
    },
    {
      "key": "prior",
      "label": "Поправка частот",
      "before": 82.7,
      "after": 83.85,
      "diff": 1.15,
      "lo": 0.57,
      "hi": 1.77,
      "fixed": 56,
      "broken": 70,
      "note": "Сдвиг логитов −0,875·log(n_c) под Balanced Accuracy. Частоты считаются строго на train фолда.",
      "significant": true
    },
    {
      "key": "tta",
      "label": "Шесть видов TTA",
      "before": 82.25,
      "after": 82.77,
      "diff": 0.52,
      "lo": -0.19,
      "hi": 1.24,
      "fixed": 62,
      "broken": 45,
      "note": "Исходный квадрат 112 px, увеличенный центр, уменьшение до 96 px и отражение каждого вида.",
      "significant": false
    },
    {
      "key": "obj",
      "label": "Бонус типа объекта",
      "before": 83.64,
      "after": 83.85,
      "diff": 0.21,
      "lo": -0.04,
      "hi": 0.47,
      "fixed": 12,
      "broken": 4,
      "note": "Мягкий множитель 1 + 0,5·q для видов, совместимых с предсказанным object_type.",
      "significant": false
    }
  ],
  "foldPseudo": [
    {
      "fold": 0,
      "before": 81.69,
      "after": 83.29,
      "diff": 1.6,
      "stdCount": 283,
      "newCount": 404,
      "totalCount": 687
    },
    {
      "fold": 1,
      "before": 80.77,
      "after": 85.4,
      "diff": 4.63,
      "stdCount": 290,
      "newCount": 396,
      "totalCount": 686
    },
    {
      "fold": 2,
      "before": 78.72,
      "after": 81.38,
      "diff": 2.66,
      "stdCount": 291,
      "newCount": 395,
      "totalCount": 686
    },
    {
      "fold": 3,
      "before": 83.12,
      "after": 83.43,
      "diff": 0.31,
      "stdCount": 270,
      "newCount": 416,
      "totalCount": 686
    },
    {
      "fold": 4,
      "before": 77.5,
      "after": 79.58,
      "diff": 2.08,
      "stdCount": 293,
      "newCount": 393,
      "totalCount": 686
    }
  ],
  "curves": [
    {
      "name": "R18 без псевдовырезок",
      "train": [
        [
          1,
          3.4252,
          3.4252
        ],
        [
          4,
          3.3056,
          3.2277
        ],
        [
          8,
          3.2249,
          3.118
        ],
        [
          12,
          3.194,
          3.0676
        ],
        [
          16,
          3.1651,
          3.0918
        ],
        [
          20,
          3.1135,
          3.0679
        ],
        [
          24,
          3.0756,
          2.9347
        ],
        [
          28,
          3.0417,
          3.0045
        ],
        [
          32,
          3.0211,
          2.9967
        ],
        [
          36,
          3.002,
          2.9832
        ],
        [
          40,
          2.9808,
          2.9863
        ],
        [
          44,
          2.9746,
          2.9201
        ],
        [
          48,
          2.9629,
          2.9547
        ],
        [
          52,
          2.9369,
          2.9127
        ],
        [
          56,
          2.9229,
          2.7675
        ],
        [
          60,
          2.8925,
          2.8455
        ],
        [
          64,
          2.8669,
          2.7527
        ],
        [
          68,
          2.8356,
          2.7112
        ],
        [
          72,
          2.7804,
          2.7135
        ],
        [
          76,
          2.7468,
          2.6007
        ],
        [
          80,
          2.7121,
          2.761
        ],
        [
          84,
          2.6779,
          2.5624
        ],
        [
          88,
          2.6443,
          2.4868
        ],
        [
          92,
          2.6079,
          2.5339
        ],
        [
          96,
          2.5771,
          2.5166
        ],
        [
          100,
          2.5422,
          2.5997
        ],
        [
          104,
          2.5107,
          2.4061
        ],
        [
          108,
          2.4767,
          2.4165
        ],
        [
          112,
          2.444,
          2.3697
        ],
        [
          116,
          2.4071,
          2.3088
        ],
        [
          120,
          2.3867,
          2.3227
        ],
        [
          124,
          2.3805,
          2.4121
        ],
        [
          128,
          2.37,
          2.304
        ],
        [
          132,
          2.3597,
          2.2485
        ],
        [
          136,
          2.311,
          2.2925
        ],
        [
          140,
          2.2878,
          2.0798
        ],
        [
          144,
          2.2472,
          2.227
        ],
        [
          148,
          2.2098,
          2.1772
        ],
        [
          152,
          2.2039,
          2.1089
        ],
        [
          156,
          2.1588,
          2.0635
        ],
        [
          160,
          2.1583,
          2.0818
        ],
        [
          164,
          2.1588,
          2.1441
        ],
        [
          168,
          2.1547,
          2.2442
        ],
        [
          172,
          2.1465,
          2.0789
        ],
        [
          176,
          2.1376,
          2.1111
        ],
        [
          180,
          2.1075,
          2.0926
        ],
        [
          184,
          2.0901,
          1.8394
        ],
        [
          188,
          2.0721,
          2.1279
        ],
        [
          192,
          2.0471,
          2.0864
        ],
        [
          196,
          2.0432,
          1.972
        ],
        [
          200,
          2.0013,
          1.9043
        ],
        [
          204,
          1.999,
          1.9052
        ],
        [
          208,
          1.9997,
          1.9901
        ],
        [
          212,
          1.9861,
          2.0471
        ],
        [
          216,
          1.995,
          1.826
        ],
        [
          220,
          1.9745,
          1.9341
        ],
        [
          224,
          1.9594,
          1.9354
        ],
        [
          228,
          1.9344,
          2.0116
        ],
        [
          232,
          1.9031,
          1.926
        ],
        [
          236,
          1.8911,
          1.8434
        ],
        [
          240,
          1.8623,
          1.7162
        ],
        [
          244,
          1.8373,
          1.6417
        ],
        [
          248,
          1.8268,
          1.9308
        ],
        [
          252,
          1.8211,
          1.7774
        ],
        [
          256,
          1.8261,
          1.9688
        ],
        [
          260,
          1.8479,
          1.9588
        ],
        [
          264,
          1.8456,
          1.7093
        ],
        [
          268,
          1.8481,
          1.6977
        ],
        [
          272,
          1.8286,
          1.7205
        ],
        [
          276,
          1.8268,
          1.993
        ],
        [
          280,
          1.8052,
          1.6985
        ],
        [
          284,
          1.7877,
          1.9149
        ],
        [
          288,
          1.7909,
          1.8187
        ],
        [
          292,
          1.7736,
          1.7664
        ],
        [
          296,
          1.7277,
          1.742
        ],
        [
          300,
          1.7392,
          1.7185
        ],
        [
          304,
          1.717,
          1.7332
        ],
        [
          308,
          1.7097,
          1.5791
        ],
        [
          312,
          1.7049,
          1.5898
        ],
        [
          316,
          1.6913,
          1.7528
        ],
        [
          320,
          1.6968,
          1.7165
        ],
        [
          324,
          1.6789,
          1.6025
        ],
        [
          328,
          1.6631,
          1.5732
        ],
        [
          332,
          1.6608,
          1.7697
        ],
        [
          336,
          1.6329,
          1.5967
        ],
        [
          340,
          1.639,
          1.5971
        ],
        [
          344,
          1.6432,
          1.6142
        ],
        [
          348,
          1.6601,
          1.6794
        ],
        [
          352,
          1.6946,
          1.8474
        ],
        [
          356,
          1.6664,
          1.5959
        ],
        [
          360,
          1.6621,
          1.6128
        ],
        [
          364,
          1.6608,
          1.7294
        ],
        [
          368,
          1.6331,
          1.6008
        ],
        [
          372,
          1.632,
          1.7687
        ],
        [
          376,
          1.6569,
          1.6269
        ],
        [
          380,
          1.6335,
          1.5924
        ],
        [
          384,
          1.6226,
          1.638
        ],
        [
          388,
          1.6215,
          1.599
        ],
        [
          392,
          1.596,
          1.6355
        ],
        [
          396,
          1.6106,
          1.5051
        ],
        [
          400,
          1.6285,
          1.7845
        ],
        [
          404,
          1.6139,
          1.5354
        ],
        [
          408,
          1.6191,
          1.5806
        ],
        [
          412,
          1.5977,
          1.568
        ],
        [
          416,
          1.6136,
          1.6856
        ],
        [
          420,
          1.6042,
          1.5013
        ],
        [
          424,
          1.6011,
          1.6379
        ],
        [
          428,
          1.6071,
          1.5763
        ],
        [
          432,
          1.5889,
          1.5888
        ],
        [
          436,
          1.5731,
          1.5868
        ],
        [
          440,
          1.5961,
          1.6538
        ],
        [
          444,
          1.6056,
          1.6573
        ],
        [
          448,
          1.604,
          1.6114
        ],
        [
          452,
          1.609,
          1.4804
        ],
        [
          456,
          1.586,
          1.4511
        ],
        [
          460,
          1.5757,
          1.5105
        ],
        [
          464,
          1.5731,
          1.5741
        ],
        [
          468,
          1.5572,
          1.5558
        ],
        [
          472,
          1.5549,
          1.5917
        ],
        [
          476,
          1.5478,
          1.5495
        ],
        [
          480,
          1.538,
          1.4305
        ],
        [
          484,
          1.5413,
          1.548
        ],
        [
          488,
          1.534,
          1.4724
        ],
        [
          492,
          1.5214,
          1.5187
        ],
        [
          496,
          1.5235,
          1.5379
        ],
        [
          500,
          1.5279,
          1.5182
        ],
        [
          504,
          1.5261,
          1.6302
        ],
        [
          508,
          1.5271,
          1.4838
        ],
        [
          512,
          1.5232,
          1.5736
        ],
        [
          516,
          1.5046,
          1.4556
        ],
        [
          520,
          1.5174,
          1.5789
        ],
        [
          524,
          1.4925,
          1.6036
        ],
        [
          528,
          1.4849,
          1.4491
        ],
        [
          532,
          1.4785,
          1.4886
        ],
        [
          536,
          1.4724,
          1.4339
        ],
        [
          540,
          1.4864,
          1.4666
        ],
        [
          544,
          1.4821,
          1.4295
        ],
        [
          548,
          1.475,
          1.4557
        ],
        [
          552,
          1.4787,
          1.5483
        ],
        [
          556,
          1.4871,
          1.5679
        ],
        [
          560,
          1.4898,
          1.5781
        ],
        [
          564,
          1.4929,
          1.6053
        ],
        [
          568,
          1.4904,
          1.5501
        ],
        [
          572,
          1.4921,
          1.5307
        ],
        [
          576,
          1.4916,
          1.6107
        ],
        [
          580,
          1.507,
          1.5206
        ],
        [
          584,
          1.5102,
          1.5312
        ],
        [
          588,
          1.5094,
          1.5425
        ],
        [
          592,
          1.5035,
          1.5206
        ],
        [
          596,
          1.4906,
          1.4402
        ],
        [
          600,
          1.4795,
          1.5509
        ],
        [
          604,
          1.4707,
          1.4512
        ],
        [
          608,
          1.4784,
          1.5577
        ],
        [
          612,
          1.4687,
          1.4134
        ],
        [
          616,
          1.4714,
          1.4899
        ],
        [
          620,
          1.4589,
          1.5317
        ],
        [
          624,
          1.4324,
          1.2378
        ],
        [
          628,
          1.4115,
          1.3906
        ],
        [
          632,
          1.4129,
          1.5163
        ],
        [
          636,
          1.4168,
          1.5248
        ],
        [
          640,
          1.4091,
          1.501
        ],
        [
          644,
          1.4267,
          1.4418
        ],
        [
          648,
          1.4309,
          1.3522
        ],
        [
          652,
          1.4181,
          1.3649
        ],
        [
          656,
          1.4162,
          1.4107
        ],
        [
          660,
          1.3996,
          1.4713
        ],
        [
          664,
          1.3807,
          1.3647
        ],
        [
          668,
          1.3845,
          1.3767
        ],
        [
          672,
          1.3895,
          1.457
        ],
        [
          676,
          1.4014,
          1.4772
        ],
        [
          680,
          1.4143,
          1.3713
        ],
        [
          684,
          1.4309,
          1.4705
        ],
        [
          688,
          1.4451,
          1.4616
        ],
        [
          692,
          1.4417,
          1.3884
        ],
        [
          696,
          1.4222,
          1.4318
        ],
        [
          700,
          1.4096,
          1.4974
        ],
        [
          704,
          1.3996,
          1.3394
        ],
        [
          708,
          1.3783,
          1.3585
        ],
        [
          712,
          1.3702,
          1.385
        ],
        [
          716,
          1.3731,
          1.4292
        ],
        [
          720,
          1.3675,
          1.3343
        ],
        [
          724,
          1.3727,
          1.4198
        ],
        [
          728,
          1.3897,
          1.3438
        ],
        [
          732,
          1.3837,
          1.3296
        ],
        [
          736,
          1.3836,
          1.3494
        ],
        [
          740,
          1.4094,
          1.4782
        ],
        [
          744,
          1.2364,
          0.6815
        ],
        [
          748,
          1.0767,
          0.6798
        ],
        [
          752,
          0.8997,
          0.6816
        ],
        [
          756,
          0.7274,
          0.6761
        ],
        [
          760,
          0.679,
          0.6775
        ],
        [
          764,
          0.6779,
          0.6747
        ],
        [
          768,
          0.6764,
          0.6748
        ],
        [
          772,
          0.6755,
          0.6741
        ],
        [
          776,
          0.6748,
          0.674
        ],
        [
          780,
          0.6741,
          0.6726
        ],
        [
          784,
          0.6736,
          0.6732
        ],
        [
          788,
          0.673,
          0.6705
        ],
        [
          792,
          0.6727,
          0.6707
        ],
        [
          796,
          0.6722,
          0.6702
        ],
        [
          800,
          0.6719,
          0.6725
        ]
      ],
      "val": [
        [
          200,
          62.23
        ],
        [
          500,
          72.9
        ],
        [
          501,
          77.5
        ],
        [
          502,
          74.12
        ],
        [
          503,
          76.31
        ],
        [
          504,
          75.12
        ],
        [
          505,
          73.85
        ],
        [
          506,
          75.62
        ],
        [
          507,
          75.71
        ],
        [
          508,
          74.93
        ],
        [
          509,
          74.77
        ],
        [
          510,
          76.26
        ],
        [
          511,
          72.4
        ],
        [
          512,
          72.06
        ],
        [
          513,
          75.3
        ],
        [
          514,
          72.07
        ],
        [
          515,
          76.37
        ],
        [
          516,
          76.34
        ],
        [
          517,
          72.36
        ],
        [
          518,
          73.49
        ],
        [
          519,
          72.39
        ],
        [
          520,
          73.36
        ],
        [
          521,
          74.73
        ],
        [
          522,
          75.35
        ],
        [
          523,
          73.04
        ],
        [
          524,
          73.34
        ],
        [
          525,
          75.81
        ],
        [
          526,
          72.43
        ],
        [
          527,
          71.82
        ],
        [
          528,
          72.69
        ],
        [
          529,
          74.23
        ],
        [
          530,
          75.93
        ],
        [
          531,
          72.52
        ],
        [
          532,
          76.68
        ],
        [
          533,
          75.77
        ],
        [
          534,
          74.5
        ],
        [
          535,
          73.47
        ],
        [
          536,
          74.61
        ],
        [
          537,
          72.73
        ],
        [
          538,
          75.79
        ],
        [
          539,
          75.08
        ],
        [
          540,
          74.61
        ],
        [
          541,
          77.29
        ],
        [
          542,
          73.66
        ],
        [
          543,
          75.54
        ],
        [
          544,
          74.46
        ],
        [
          545,
          76.19
        ],
        [
          546,
          73.94
        ],
        [
          547,
          76.22
        ],
        [
          548,
          75.4
        ],
        [
          549,
          75.05
        ],
        [
          550,
          74.44
        ],
        [
          551,
          75.92
        ],
        [
          552,
          78.19
        ],
        [
          553,
          77.76
        ],
        [
          554,
          74.68
        ],
        [
          555,
          74.05
        ],
        [
          556,
          74.55
        ],
        [
          557,
          76.8
        ],
        [
          558,
          74.18
        ],
        [
          559,
          76.92
        ],
        [
          560,
          73.99
        ],
        [
          561,
          76.61
        ],
        [
          562,
          78.55
        ],
        [
          563,
          74.55
        ],
        [
          564,
          76.06
        ],
        [
          565,
          74.05
        ],
        [
          566,
          74.13
        ],
        [
          567,
          73.97
        ],
        [
          568,
          77.57
        ],
        [
          569,
          73.74
        ],
        [
          570,
          75.54
        ],
        [
          571,
          73.28
        ],
        [
          572,
          75.37
        ],
        [
          573,
          73.17
        ],
        [
          574,
          77.16
        ],
        [
          575,
          78.11
        ],
        [
          576,
          74.58
        ],
        [
          577,
          75.9
        ],
        [
          578,
          76.65
        ],
        [
          579,
          75.24
        ],
        [
          580,
          75.2
        ],
        [
          581,
          77.28
        ],
        [
          582,
          76.96
        ],
        [
          583,
          72.64
        ],
        [
          584,
          77.15
        ],
        [
          585,
          72.51
        ],
        [
          586,
          76.49
        ],
        [
          587,
          78.34
        ],
        [
          588,
          75.23
        ],
        [
          589,
          74.19
        ],
        [
          590,
          76.21
        ],
        [
          591,
          74.05
        ],
        [
          592,
          75.82
        ],
        [
          593,
          77.31
        ],
        [
          594,
          78.04
        ],
        [
          595,
          76.61
        ],
        [
          596,
          78.03
        ],
        [
          597,
          78.35
        ],
        [
          598,
          77.75
        ],
        [
          599,
          76.81
        ],
        [
          600,
          77.86
        ],
        [
          601,
          77.83
        ],
        [
          602,
          77.46
        ],
        [
          603,
          78.97
        ],
        [
          604,
          77.68
        ],
        [
          605,
          76.94
        ],
        [
          606,
          75.36
        ],
        [
          607,
          77.72
        ],
        [
          608,
          75.09
        ],
        [
          609,
          78.54
        ],
        [
          610,
          77.88
        ],
        [
          611,
          74.77
        ],
        [
          612,
          75.81
        ],
        [
          613,
          75.1
        ],
        [
          614,
          77.56
        ],
        [
          615,
          77.11
        ],
        [
          616,
          75.47
        ],
        [
          617,
          75.32
        ],
        [
          618,
          75.13
        ],
        [
          619,
          80.01
        ],
        [
          620,
          78.72
        ],
        [
          621,
          78.54
        ],
        [
          622,
          76.45
        ],
        [
          623,
          78.45
        ],
        [
          624,
          78.81
        ],
        [
          625,
          77.29
        ],
        [
          626,
          76.48
        ],
        [
          627,
          74.58
        ],
        [
          628,
          76.7
        ],
        [
          629,
          78.44
        ],
        [
          630,
          76.88
        ],
        [
          631,
          76.84
        ],
        [
          632,
          77.09
        ],
        [
          633,
          76.18
        ],
        [
          634,
          77.59
        ],
        [
          635,
          76.92
        ],
        [
          636,
          76.62
        ],
        [
          637,
          77.38
        ],
        [
          638,
          76.43
        ],
        [
          639,
          76.55
        ],
        [
          640,
          78.24
        ],
        [
          641,
          76.44
        ],
        [
          642,
          77.02
        ],
        [
          643,
          79.1
        ],
        [
          644,
          77.04
        ],
        [
          645,
          78.2
        ],
        [
          646,
          78.44
        ],
        [
          647,
          76.32
        ],
        [
          648,
          77.26
        ],
        [
          649,
          76.73
        ],
        [
          650,
          78.15
        ],
        [
          651,
          79.45
        ],
        [
          652,
          79.11
        ],
        [
          653,
          78.4
        ],
        [
          654,
          79.01
        ],
        [
          655,
          77.52
        ],
        [
          656,
          76.96
        ],
        [
          657,
          77.1
        ],
        [
          658,
          77.66
        ],
        [
          659,
          77.9
        ],
        [
          660,
          76.94
        ],
        [
          661,
          75.88
        ],
        [
          662,
          76.52
        ],
        [
          663,
          76.96
        ],
        [
          664,
          77.35
        ],
        [
          665,
          77.16
        ],
        [
          666,
          75.1
        ],
        [
          667,
          77.61
        ],
        [
          668,
          76.57
        ],
        [
          669,
          77.66
        ],
        [
          670,
          77.54
        ],
        [
          671,
          76.89
        ],
        [
          672,
          78.98
        ],
        [
          673,
          77.96
        ],
        [
          674,
          77.43
        ],
        [
          675,
          76.92
        ],
        [
          676,
          77.05
        ],
        [
          677,
          77.09
        ],
        [
          678,
          76.59
        ],
        [
          679,
          76.59
        ],
        [
          680,
          76.56
        ],
        [
          681,
          76.61
        ],
        [
          682,
          76.38
        ],
        [
          683,
          77.1
        ],
        [
          684,
          79.36
        ],
        [
          685,
          78.06
        ],
        [
          686,
          78.19
        ],
        [
          687,
          78.74
        ],
        [
          688,
          78.15
        ],
        [
          689,
          76.88
        ],
        [
          690,
          76.39
        ],
        [
          691,
          76.68
        ],
        [
          692,
          76.99
        ],
        [
          693,
          77.46
        ],
        [
          694,
          78.19
        ],
        [
          695,
          78.38
        ],
        [
          696,
          79.04
        ],
        [
          697,
          77.75
        ],
        [
          698,
          77.52
        ],
        [
          699,
          78.65
        ],
        [
          700,
          78.61
        ],
        [
          701,
          78.17
        ],
        [
          702,
          78.11
        ],
        [
          703,
          77.16
        ],
        [
          704,
          77.85
        ],
        [
          705,
          77.95
        ],
        [
          706,
          76.78
        ],
        [
          707,
          78.6
        ],
        [
          708,
          78.94
        ],
        [
          709,
          77.86
        ],
        [
          710,
          77.78
        ],
        [
          711,
          78.24
        ],
        [
          712,
          78.19
        ],
        [
          713,
          78.41
        ],
        [
          714,
          79.68
        ],
        [
          715,
          78.84
        ],
        [
          716,
          79.36
        ],
        [
          717,
          78.76
        ],
        [
          718,
          79.35
        ],
        [
          719,
          78.06
        ],
        [
          720,
          80.04
        ],
        [
          721,
          79.12
        ],
        [
          722,
          78.84
        ],
        [
          723,
          76.94
        ],
        [
          724,
          78.89
        ],
        [
          725,
          79.22
        ],
        [
          726,
          77.65
        ],
        [
          727,
          77.68
        ],
        [
          728,
          78.3
        ],
        [
          729,
          77.99
        ],
        [
          730,
          78.45
        ],
        [
          731,
          77.68
        ],
        [
          732,
          77.05
        ],
        [
          733,
          77.41
        ],
        [
          734,
          78.84
        ],
        [
          735,
          77.84
        ],
        [
          736,
          78.49
        ],
        [
          737,
          77.8
        ],
        [
          738,
          77.42
        ],
        [
          739,
          76.69
        ],
        [
          740,
          77.15
        ],
        [
          741,
          77.09
        ],
        [
          742,
          76.95
        ],
        [
          743,
          77.22
        ],
        [
          744,
          78.5
        ],
        [
          745,
          76.74
        ],
        [
          746,
          77.31
        ],
        [
          747,
          76.71
        ],
        [
          748,
          77.17
        ],
        [
          749,
          77.7
        ],
        [
          750,
          77.46
        ],
        [
          751,
          77.56
        ],
        [
          752,
          78.24
        ],
        [
          753,
          77.15
        ],
        [
          754,
          77.63
        ],
        [
          755,
          77.17
        ],
        [
          756,
          77.14
        ],
        [
          757,
          77.98
        ],
        [
          758,
          78.11
        ],
        [
          759,
          77.74
        ],
        [
          760,
          77.82
        ],
        [
          761,
          77.7
        ],
        [
          762,
          79.17
        ],
        [
          763,
          77.88
        ],
        [
          764,
          77.98
        ],
        [
          765,
          78.95
        ],
        [
          766,
          77.97
        ],
        [
          767,
          77.73
        ],
        [
          768,
          78.7
        ],
        [
          769,
          78.73
        ],
        [
          770,
          77.83
        ],
        [
          771,
          79.51
        ],
        [
          772,
          78.08
        ],
        [
          773,
          79.23
        ],
        [
          774,
          78.81
        ],
        [
          775,
          78.53
        ],
        [
          776,
          78.12
        ],
        [
          777,
          78.42
        ],
        [
          778,
          78.36
        ],
        [
          779,
          78.86
        ],
        [
          780,
          78.86
        ],
        [
          781,
          77.37
        ],
        [
          782,
          79.31
        ],
        [
          783,
          78.84
        ],
        [
          784,
          77.88
        ],
        [
          785,
          78.56
        ],
        [
          786,
          79.57
        ],
        [
          787,
          78.88
        ],
        [
          788,
          79.81
        ],
        [
          789,
          79.53
        ],
        [
          790,
          78.71
        ],
        [
          791,
          78.83
        ],
        [
          792,
          78.73
        ],
        [
          793,
          78.47
        ],
        [
          794,
          78.55
        ],
        [
          795,
          78.36
        ],
        [
          796,
          78.04
        ],
        [
          797,
          77.77
        ],
        [
          798,
          77.89
        ],
        [
          799,
          79.54
        ],
        [
          800,
          78.24
        ]
      ],
      "bestEpoch": 720,
      "bestBa": 80.04
    },
    {
      "name": "R18 с псевдовырезками",
      "train": [
        [
          1,
          4.0656,
          4.0656
        ],
        [
          4,
          3.914,
          3.8352
        ],
        [
          8,
          3.8342,
          3.7225
        ],
        [
          12,
          3.7876,
          3.6923
        ],
        [
          16,
          3.7409,
          3.693
        ],
        [
          20,
          3.6689,
          3.5288
        ],
        [
          24,
          3.6158,
          3.5024
        ],
        [
          28,
          3.5742,
          3.5116
        ],
        [
          32,
          3.5407,
          3.4685
        ],
        [
          36,
          3.5071,
          3.4968
        ],
        [
          40,
          3.4837,
          3.3802
        ],
        [
          44,
          3.4512,
          3.5144
        ],
        [
          48,
          3.4287,
          3.3184
        ],
        [
          52,
          3.394,
          3.434
        ],
        [
          56,
          3.3519,
          3.2282
        ],
        [
          60,
          3.3327,
          3.2238
        ],
        [
          64,
          3.2769,
          3.2084
        ],
        [
          68,
          3.2441,
          3.0687
        ],
        [
          72,
          3.1811,
          3.0368
        ],
        [
          76,
          3.1228,
          2.9919
        ],
        [
          80,
          3.0776,
          2.9496
        ],
        [
          84,
          3.0313,
          2.9393
        ],
        [
          88,
          2.9996,
          2.9092
        ],
        [
          92,
          2.9819,
          2.8818
        ],
        [
          96,
          2.9386,
          2.8019
        ],
        [
          100,
          2.913,
          2.8669
        ],
        [
          104,
          2.8799,
          2.85
        ],
        [
          108,
          2.8388,
          2.7342
        ],
        [
          112,
          2.8154,
          2.8769
        ],
        [
          116,
          2.7741,
          2.6192
        ],
        [
          120,
          2.7321,
          2.6457
        ],
        [
          124,
          2.6985,
          2.6477
        ],
        [
          128,
          2.6806,
          2.5976
        ],
        [
          132,
          2.6202,
          2.609
        ],
        [
          136,
          2.602,
          2.6416
        ],
        [
          140,
          2.5663,
          2.502
        ],
        [
          144,
          2.5473,
          2.6325
        ],
        [
          148,
          2.5442,
          2.5213
        ],
        [
          152,
          2.5096,
          2.4498
        ],
        [
          156,
          2.4816,
          2.4172
        ],
        [
          160,
          2.465,
          2.4842
        ],
        [
          164,
          2.4401,
          2.573
        ],
        [
          168,
          2.4229,
          2.3347
        ],
        [
          172,
          2.3881,
          2.3969
        ],
        [
          176,
          2.3844,
          2.3951
        ],
        [
          180,
          2.3476,
          2.1011
        ],
        [
          184,
          2.3069,
          2.2485
        ],
        [
          188,
          2.2954,
          2.3866
        ],
        [
          192,
          2.2861,
          2.4678
        ],
        [
          196,
          2.2814,
          2.1233
        ],
        [
          200,
          2.2792,
          2.1151
        ],
        [
          204,
          2.2856,
          2.2748
        ],
        [
          208,
          2.2451,
          2.258
        ],
        [
          212,
          2.2041,
          2.1592
        ],
        [
          216,
          2.1905,
          2.0485
        ],
        [
          220,
          2.1849,
          2.1864
        ],
        [
          224,
          2.174,
          2.113
        ],
        [
          228,
          2.1564,
          2.2459
        ],
        [
          232,
          2.1541,
          2.2922
        ],
        [
          236,
          2.1522,
          2.1297
        ],
        [
          240,
          2.132,
          2.1018
        ],
        [
          244,
          2.1122,
          2.0364
        ],
        [
          248,
          2.0903,
          1.9163
        ],
        [
          252,
          2.0581,
          2.027
        ],
        [
          256,
          2.0346,
          2.0335
        ],
        [
          260,
          2.0226,
          1.9635
        ],
        [
          264,
          2.0373,
          2.1373
        ],
        [
          268,
          2.0224,
          1.9345
        ],
        [
          272,
          2.0286,
          2.0749
        ],
        [
          276,
          2.0281,
          2.026
        ],
        [
          280,
          1.9974,
          1.8685
        ],
        [
          284,
          1.9938,
          1.9294
        ],
        [
          288,
          1.9873,
          1.9223
        ],
        [
          292,
          1.974,
          2.0173
        ],
        [
          296,
          1.9746,
          2.0044
        ],
        [
          300,
          1.9829,
          1.997
        ],
        [
          304,
          1.9945,
          1.9065
        ],
        [
          308,
          1.993,
          2.0302
        ],
        [
          312,
          1.9584,
          1.8896
        ],
        [
          316,
          1.9515,
          1.9179
        ],
        [
          320,
          1.9413,
          1.9622
        ],
        [
          324,
          1.9525,
          2.1747
        ],
        [
          328,
          1.9415,
          2.1192
        ],
        [
          332,
          1.909,
          1.8928
        ],
        [
          336,
          1.8716,
          1.8021
        ],
        [
          340,
          1.8466,
          1.8878
        ],
        [
          344,
          1.8482,
          1.8052
        ],
        [
          348,
          1.848,
          1.8763
        ],
        [
          352,
          1.8532,
          1.848
        ],
        [
          356,
          1.8754,
          1.8775
        ],
        [
          360,
          1.853,
          1.8051
        ],
        [
          364,
          1.8511,
          1.9023
        ],
        [
          368,
          1.8578,
          1.8578
        ],
        [
          372,
          1.8593,
          1.9131
        ],
        [
          376,
          1.8709,
          1.8806
        ],
        [
          380,
          1.8718,
          1.8477
        ],
        [
          384,
          1.8736,
          1.8685
        ],
        [
          388,
          1.8847,
          1.9374
        ],
        [
          392,
          1.8612,
          1.7941
        ],
        [
          396,
          1.8684,
          1.8963
        ],
        [
          400,
          1.8265,
          1.6201
        ],
        [
          404,
          1.8011,
          1.8092
        ],
        [
          408,
          1.7878,
          1.7318
        ],
        [
          412,
          1.7795,
          1.7509
        ],
        [
          416,
          1.7557,
          1.691
        ],
        [
          420,
          1.78,
          1.9371
        ],
        [
          424,
          1.7897,
          1.8116
        ],
        [
          428,
          1.7744,
          1.6069
        ],
        [
          432,
          1.7817,
          1.6513
        ],
        [
          436,
          1.7772,
          1.5888
        ],
        [
          440,
          1.7576,
          1.8832
        ],
        [
          444,
          1.7464,
          1.7398
        ],
        [
          448,
          1.7535,
          1.7578
        ],
        [
          452,
          1.7131,
          1.6047
        ],
        [
          456,
          1.714,
          1.6254
        ],
        [
          460,
          1.6925,
          1.7487
        ],
        [
          464,
          1.6867,
          1.6863
        ],
        [
          468,
          1.7184,
          1.672
        ],
        [
          472,
          1.7195,
          1.6532
        ],
        [
          476,
          1.7324,
          1.7325
        ],
        [
          480,
          1.7193,
          1.6856
        ],
        [
          484,
          1.7189,
          1.7497
        ],
        [
          488,
          1.7236,
          1.6274
        ],
        [
          492,
          1.7368,
          1.824
        ],
        [
          496,
          1.726,
          1.6495
        ],
        [
          500,
          1.7017,
          1.7081
        ],
        [
          504,
          1.6953,
          1.835
        ],
        [
          508,
          1.6877,
          1.783
        ],
        [
          512,
          1.7074,
          1.6481
        ],
        [
          516,
          1.7087,
          1.6341
        ],
        [
          520,
          1.7144,
          1.7125
        ],
        [
          524,
          1.6973,
          1.6817
        ],
        [
          528,
          1.6828,
          1.9181
        ],
        [
          532,
          1.6763,
          1.5501
        ],
        [
          536,
          1.6583,
          1.5898
        ],
        [
          540,
          1.6664,
          1.6348
        ],
        [
          544,
          1.6345,
          1.5722
        ],
        [
          548,
          1.5977,
          1.5899
        ],
        [
          552,
          1.6095,
          1.7002
        ],
        [
          556,
          1.605,
          1.5852
        ],
        [
          560,
          1.6238,
          1.7382
        ],
        [
          564,
          1.6448,
          1.6773
        ],
        [
          568,
          1.6229,
          1.5596
        ],
        [
          572,
          1.6343,
          1.6877
        ],
        [
          576,
          1.6232,
          1.6236
        ],
        [
          580,
          1.6025,
          1.5928
        ],
        [
          584,
          1.6165,
          1.662
        ],
        [
          588,
          1.6135,
          1.6403
        ],
        [
          592,
          1.6049,
          1.5338
        ],
        [
          596,
          1.6153,
          1.7709
        ],
        [
          600,
          1.6254,
          1.5517
        ],
        [
          604,
          1.6119,
          1.6613
        ],
        [
          608,
          1.6138,
          1.5618
        ],
        [
          612,
          1.6203,
          1.7246
        ],
        [
          616,
          1.5936,
          1.7145
        ],
        [
          620,
          1.5915,
          1.6229
        ],
        [
          624,
          1.5806,
          1.4271
        ],
        [
          628,
          1.575,
          1.5378
        ],
        [
          632,
          1.5503,
          1.4584
        ],
        [
          636,
          1.5377,
          1.4368
        ],
        [
          640,
          1.5462,
          1.6855
        ],
        [
          644,
          1.5615,
          1.4709
        ],
        [
          648,
          1.5859,
          1.8003
        ],
        [
          652,
          1.6064,
          1.5926
        ],
        [
          656,
          1.5992,
          1.4628
        ],
        [
          660,
          1.5781,
          1.4908
        ],
        [
          664,
          1.5811,
          1.5765
        ],
        [
          668,
          1.5701,
          1.6371
        ],
        [
          672,
          1.5684,
          1.555
        ],
        [
          676,
          1.5782,
          1.6372
        ],
        [
          680,
          1.584,
          1.7168
        ],
        [
          684,
          1.5772,
          1.4933
        ],
        [
          688,
          1.5548,
          1.5845
        ],
        [
          692,
          1.5544,
          1.5915
        ],
        [
          696,
          1.5448,
          1.4166
        ],
        [
          700,
          1.5143,
          1.51
        ],
        [
          704,
          1.5251,
          1.6113
        ],
        [
          708,
          1.5506,
          1.5676
        ],
        [
          712,
          1.5574,
          1.6078
        ],
        [
          716,
          1.5649,
          1.4855
        ],
        [
          720,
          1.5664,
          1.6021
        ],
        [
          724,
          1.5402,
          1.5691
        ],
        [
          728,
          1.5213,
          1.5409
        ],
        [
          732,
          1.5274,
          1.6317
        ],
        [
          736,
          1.5539,
          1.5926
        ],
        [
          740,
          1.5416,
          1.4731
        ],
        [
          744,
          1.3865,
          0.832
        ],
        [
          748,
          1.2179,
          0.836
        ],
        [
          752,
          1.0356,
          0.8245
        ],
        [
          756,
          0.8703,
          0.8223
        ],
        [
          760,
          0.8315,
          0.836
        ],
        [
          764,
          0.83,
          0.8252
        ],
        [
          768,
          0.8263,
          0.8193
        ],
        [
          772,
          0.8264,
          0.8248
        ],
        [
          776,
          0.8262,
          0.8207
        ],
        [
          780,
          0.8259,
          0.8242
        ],
        [
          784,
          0.8249,
          0.819
        ],
        [
          788,
          0.8268,
          0.8268
        ],
        [
          792,
          0.8264,
          0.8173
        ],
        [
          796,
          0.8259,
          0.8198
        ],
        [
          800,
          0.8275,
          0.8279
        ]
      ],
      "val": [
        [
          200,
          63.1
        ],
        [
          500,
          74.16
        ],
        [
          501,
          74.87
        ],
        [
          502,
          75.06
        ],
        [
          503,
          73.62
        ],
        [
          504,
          74.51
        ],
        [
          505,
          74.22
        ],
        [
          506,
          75.02
        ],
        [
          507,
          74.41
        ],
        [
          508,
          75.33
        ],
        [
          509,
          73.41
        ],
        [
          510,
          76.12
        ],
        [
          511,
          74.29
        ],
        [
          512,
          75.99
        ],
        [
          513,
          76.07
        ],
        [
          514,
          72.89
        ],
        [
          515,
          75.06
        ],
        [
          516,
          77.04
        ],
        [
          517,
          74.71
        ],
        [
          518,
          74.23
        ],
        [
          519,
          73.31
        ],
        [
          520,
          76.65
        ],
        [
          521,
          77.9
        ],
        [
          522,
          72.85
        ],
        [
          523,
          77.53
        ],
        [
          524,
          77.03
        ],
        [
          525,
          75.41
        ],
        [
          526,
          76.72
        ],
        [
          527,
          74.34
        ],
        [
          528,
          76.28
        ],
        [
          529,
          73.65
        ],
        [
          530,
          76.22
        ],
        [
          531,
          72.55
        ],
        [
          532,
          76.79
        ],
        [
          533,
          74.77
        ],
        [
          534,
          75.97
        ],
        [
          535,
          76.28
        ],
        [
          536,
          77.82
        ],
        [
          537,
          76.45
        ],
        [
          538,
          75.96
        ],
        [
          539,
          74.98
        ],
        [
          540,
          75.03
        ],
        [
          541,
          76.06
        ],
        [
          542,
          76.86
        ],
        [
          543,
          75.85
        ],
        [
          544,
          76.5
        ],
        [
          545,
          75.4
        ],
        [
          546,
          76.62
        ],
        [
          547,
          78.58
        ],
        [
          548,
          77.55
        ],
        [
          549,
          77.03
        ],
        [
          550,
          75.07
        ],
        [
          551,
          75.44
        ],
        [
          552,
          75.92
        ],
        [
          553,
          76.47
        ],
        [
          554,
          76.4
        ],
        [
          555,
          74.87
        ],
        [
          556,
          73.61
        ],
        [
          557,
          77.07
        ],
        [
          558,
          76.65
        ],
        [
          559,
          76.49
        ],
        [
          560,
          74.2
        ],
        [
          561,
          75.65
        ],
        [
          562,
          78.08
        ],
        [
          563,
          74.18
        ],
        [
          564,
          75.24
        ],
        [
          565,
          77.07
        ],
        [
          566,
          76.36
        ],
        [
          567,
          75.41
        ],
        [
          568,
          77.9
        ],
        [
          569,
          76.25
        ],
        [
          570,
          77.68
        ],
        [
          571,
          77.92
        ],
        [
          572,
          75.86
        ],
        [
          573,
          76.2
        ],
        [
          574,
          79.55
        ],
        [
          575,
          78.23
        ],
        [
          576,
          77.62
        ],
        [
          577,
          75.94
        ],
        [
          578,
          76.33
        ],
        [
          579,
          78.81
        ],
        [
          580,
          77.24
        ],
        [
          581,
          77.05
        ],
        [
          582,
          74.53
        ],
        [
          583,
          74.24
        ],
        [
          584,
          77.21
        ],
        [
          585,
          76.62
        ],
        [
          586,
          77.36
        ],
        [
          587,
          76.9
        ],
        [
          588,
          77.95
        ],
        [
          589,
          76.19
        ],
        [
          590,
          75.13
        ],
        [
          591,
          76.31
        ],
        [
          592,
          78.33
        ],
        [
          593,
          74.18
        ],
        [
          594,
          75.54
        ],
        [
          595,
          77.23
        ],
        [
          596,
          74.59
        ],
        [
          597,
          75.72
        ],
        [
          598,
          76.7
        ],
        [
          599,
          77.02
        ],
        [
          600,
          75.36
        ],
        [
          601,
          75.77
        ],
        [
          602,
          77.53
        ],
        [
          603,
          78.43
        ],
        [
          604,
          76.83
        ],
        [
          605,
          76.84
        ],
        [
          606,
          74.29
        ],
        [
          607,
          78.45
        ],
        [
          608,
          77.27
        ],
        [
          609,
          78.52
        ],
        [
          610,
          76.68
        ],
        [
          611,
          77.31
        ],
        [
          612,
          76.48
        ],
        [
          613,
          79.89
        ],
        [
          614,
          76.47
        ],
        [
          615,
          77.48
        ],
        [
          616,
          78.32
        ],
        [
          617,
          78.04
        ],
        [
          618,
          79.26
        ],
        [
          619,
          77.55
        ],
        [
          620,
          77.19
        ],
        [
          621,
          77.23
        ],
        [
          622,
          78.05
        ],
        [
          623,
          78.21
        ],
        [
          624,
          78.22
        ],
        [
          625,
          78.02
        ],
        [
          626,
          79.27
        ],
        [
          627,
          77.53
        ],
        [
          628,
          77.54
        ],
        [
          629,
          78.15
        ],
        [
          630,
          80.31
        ],
        [
          631,
          77.97
        ],
        [
          632,
          78.82
        ],
        [
          633,
          76.79
        ],
        [
          634,
          76.47
        ],
        [
          635,
          78.61
        ],
        [
          636,
          77.85
        ],
        [
          637,
          78.08
        ],
        [
          638,
          77.07
        ],
        [
          639,
          79.08
        ],
        [
          640,
          76.87
        ],
        [
          641,
          76.42
        ],
        [
          642,
          78.76
        ],
        [
          643,
          80.52
        ],
        [
          644,
          77.11
        ],
        [
          645,
          79.39
        ],
        [
          646,
          77.27
        ],
        [
          647,
          77.37
        ],
        [
          648,
          77.63
        ],
        [
          649,
          77.28
        ],
        [
          650,
          77.14
        ],
        [
          651,
          78.24
        ],
        [
          652,
          77.76
        ],
        [
          653,
          78.38
        ],
        [
          654,
          79.71
        ],
        [
          655,
          80.21
        ],
        [
          656,
          79.17
        ],
        [
          657,
          79.76
        ],
        [
          658,
          81.33
        ],
        [
          659,
          79.86
        ],
        [
          660,
          79.36
        ],
        [
          661,
          77.91
        ],
        [
          662,
          78.12
        ],
        [
          663,
          78.21
        ],
        [
          664,
          79.73
        ],
        [
          665,
          80.11
        ],
        [
          666,
          78.8
        ],
        [
          667,
          79.19
        ],
        [
          668,
          78.8
        ],
        [
          669,
          80.33
        ],
        [
          670,
          79.34
        ],
        [
          671,
          78.72
        ],
        [
          672,
          79.38
        ],
        [
          673,
          79.65
        ],
        [
          674,
          80.1
        ],
        [
          675,
          79.71
        ],
        [
          676,
          78.63
        ],
        [
          677,
          77.51
        ],
        [
          678,
          75.24
        ],
        [
          679,
          77.74
        ],
        [
          680,
          80.42
        ],
        [
          681,
          78.9
        ],
        [
          682,
          80.08
        ],
        [
          683,
          79.66
        ],
        [
          684,
          79.69
        ],
        [
          685,
          80.35
        ],
        [
          686,
          79.26
        ],
        [
          687,
          80.79
        ],
        [
          688,
          78.92
        ],
        [
          689,
          78.46
        ],
        [
          690,
          77.92
        ],
        [
          691,
          80.02
        ],
        [
          692,
          79.51
        ],
        [
          693,
          78.73
        ],
        [
          694,
          79.14
        ],
        [
          695,
          79.44
        ],
        [
          696,
          78.18
        ],
        [
          697,
          78.65
        ],
        [
          698,
          78.33
        ],
        [
          699,
          77.59
        ],
        [
          700,
          80.06
        ],
        [
          701,
          79.07
        ],
        [
          702,
          79.69
        ],
        [
          703,
          79.99
        ],
        [
          704,
          78.23
        ],
        [
          705,
          79.36
        ],
        [
          706,
          77.78
        ],
        [
          707,
          79.5
        ],
        [
          708,
          78.7
        ],
        [
          709,
          79.43
        ],
        [
          710,
          78.74
        ],
        [
          711,
          78.68
        ],
        [
          712,
          79.02
        ],
        [
          713,
          80.07
        ],
        [
          714,
          79.44
        ],
        [
          715,
          78.88
        ],
        [
          716,
          79.56
        ],
        [
          717,
          78.73
        ],
        [
          718,
          77.19
        ],
        [
          719,
          78.87
        ],
        [
          720,
          79.48
        ],
        [
          721,
          79.3
        ],
        [
          722,
          79.69
        ],
        [
          723,
          80.26
        ],
        [
          724,
          79.56
        ],
        [
          725,
          78.86
        ],
        [
          726,
          80.36
        ],
        [
          727,
          78.43
        ],
        [
          728,
          78.9
        ],
        [
          729,
          79.73
        ],
        [
          730,
          80.71
        ],
        [
          731,
          78.5
        ],
        [
          732,
          80.05
        ],
        [
          733,
          80.32
        ],
        [
          734,
          80.42
        ],
        [
          735,
          79.86
        ],
        [
          736,
          79.15
        ],
        [
          737,
          78.46
        ],
        [
          738,
          79.77
        ],
        [
          739,
          78.89
        ],
        [
          740,
          79.65
        ],
        [
          741,
          79.57
        ],
        [
          742,
          79.35
        ],
        [
          743,
          79.66
        ],
        [
          744,
          80.5
        ],
        [
          745,
          81.09
        ],
        [
          746,
          78.26
        ],
        [
          747,
          79.41
        ],
        [
          748,
          79.22
        ],
        [
          749,
          79.66
        ],
        [
          750,
          79.46
        ],
        [
          751,
          79.97
        ],
        [
          752,
          80.96
        ],
        [
          753,
          80.36
        ],
        [
          754,
          80.21
        ],
        [
          755,
          80.48
        ],
        [
          756,
          80.38
        ],
        [
          757,
          80.37
        ],
        [
          758,
          79.52
        ],
        [
          759,
          79.77
        ],
        [
          760,
          80.28
        ],
        [
          761,
          80.69
        ],
        [
          762,
          79.95
        ],
        [
          763,
          80.5
        ],
        [
          764,
          80.23
        ],
        [
          765,
          79.5
        ],
        [
          766,
          80.85
        ],
        [
          767,
          79.64
        ],
        [
          768,
          80.69
        ],
        [
          769,
          80.7
        ],
        [
          770,
          80.98
        ],
        [
          771,
          79.67
        ],
        [
          772,
          79.88
        ],
        [
          773,
          79.83
        ],
        [
          774,
          79.65
        ],
        [
          775,
          80.28
        ],
        [
          776,
          79.96
        ],
        [
          777,
          79.48
        ],
        [
          778,
          79.36
        ],
        [
          779,
          79.37
        ],
        [
          780,
          80.26
        ],
        [
          781,
          78.93
        ],
        [
          782,
          81.41
        ],
        [
          783,
          80.66
        ],
        [
          784,
          79.98
        ],
        [
          785,
          78.97
        ],
        [
          786,
          79.52
        ],
        [
          787,
          79.61
        ],
        [
          788,
          80.55
        ],
        [
          789,
          79.96
        ],
        [
          790,
          81.27
        ],
        [
          791,
          80.53
        ],
        [
          792,
          80.24
        ],
        [
          793,
          79.94
        ],
        [
          794,
          79.72
        ],
        [
          795,
          79.97
        ],
        [
          796,
          78.92
        ],
        [
          797,
          80.24
        ],
        [
          798,
          78.78
        ],
        [
          799,
          80.61
        ],
        [
          800,
          80.49
        ]
      ],
      "bestEpoch": 782,
      "bestBa": 81.41
    },
    {
      "name": "DN121 с псевдовырезками",
      "train": [
        [
          1,
          4.1641,
          4.1641
        ],
        [
          4,
          3.9792,
          3.8274
        ],
        [
          8,
          3.8667,
          3.7003
        ],
        [
          12,
          3.798,
          3.6518
        ],
        [
          16,
          3.7544,
          3.6555
        ],
        [
          20,
          3.6694,
          3.558
        ],
        [
          24,
          3.613,
          3.4743
        ],
        [
          28,
          3.5793,
          3.5592
        ],
        [
          32,
          3.543,
          3.43
        ],
        [
          36,
          3.5051,
          3.455
        ],
        [
          40,
          3.482,
          3.4744
        ],
        [
          44,
          3.4614,
          3.4658
        ],
        [
          48,
          3.4352,
          3.3357
        ],
        [
          52,
          3.406,
          3.4072
        ],
        [
          56,
          3.3638,
          3.272
        ],
        [
          60,
          3.3465,
          3.32
        ],
        [
          64,
          3.3094,
          3.2365
        ],
        [
          68,
          3.2968,
          3.2735
        ],
        [
          72,
          3.2638,
          3.1869
        ],
        [
          76,
          3.2136,
          3.135
        ],
        [
          80,
          3.1629,
          3.0568
        ],
        [
          84,
          3.1053,
          2.9196
        ],
        [
          88,
          3.0553,
          3.0283
        ],
        [
          92,
          3.015,
          2.8733
        ],
        [
          96,
          2.9649,
          2.7276
        ],
        [
          100,
          2.9214,
          2.8984
        ],
        [
          104,
          2.8688,
          2.8547
        ],
        [
          108,
          2.8262,
          2.8599
        ],
        [
          112,
          2.8009,
          2.7321
        ],
        [
          116,
          2.7839,
          2.7537
        ],
        [
          120,
          2.7862,
          2.7239
        ],
        [
          124,
          2.7464,
          2.6546
        ],
        [
          128,
          2.6953,
          2.4357
        ],
        [
          132,
          2.6448,
          2.5302
        ],
        [
          136,
          2.6017,
          2.5934
        ],
        [
          140,
          2.5706,
          2.5153
        ],
        [
          144,
          2.5557,
          2.6799
        ],
        [
          148,
          2.5444,
          2.4761
        ],
        [
          152,
          2.5202,
          2.3634
        ],
        [
          156,
          2.5025,
          2.4464
        ],
        [
          160,
          2.47,
          2.4946
        ],
        [
          164,
          2.4522,
          2.2978
        ],
        [
          168,
          2.4595,
          2.5287
        ],
        [
          172,
          2.4144,
          2.1798
        ],
        [
          176,
          2.4366,
          2.6036
        ],
        [
          180,
          2.3894,
          2.2743
        ],
        [
          184,
          2.3553,
          2.271
        ],
        [
          188,
          2.3662,
          2.2319
        ],
        [
          192,
          2.3347,
          2.4123
        ],
        [
          196,
          2.3392,
          2.2593
        ],
        [
          200,
          2.3287,
          2.2898
        ],
        [
          204,
          2.2886,
          2.2779
        ],
        [
          208,
          2.281,
          2.0418
        ],
        [
          212,
          2.2472,
          2.3203
        ],
        [
          216,
          2.2503,
          2.4452
        ],
        [
          220,
          2.2395,
          2.1871
        ],
        [
          224,
          2.2139,
          2.0813
        ],
        [
          228,
          2.1985,
          2.0865
        ],
        [
          232,
          2.1878,
          2.3008
        ],
        [
          236,
          2.1535,
          2.1516
        ],
        [
          240,
          2.1573,
          2.2458
        ],
        [
          244,
          2.1636,
          2.1443
        ],
        [
          248,
          2.1492,
          1.945
        ],
        [
          252,
          2.1564,
          2.1563
        ],
        [
          256,
          2.1367,
          2.0879
        ],
        [
          260,
          2.1057,
          2.1184
        ],
        [
          264,
          2.0977,
          2.1626
        ],
        [
          268,
          2.0824,
          2.1855
        ],
        [
          272,
          2.0838,
          2.0385
        ],
        [
          276,
          2.0619,
          1.887
        ],
        [
          280,
          2.0656,
          2.1146
        ],
        [
          284,
          2.0478,
          1.988
        ],
        [
          288,
          2.0266,
          1.983
        ],
        [
          292,
          2.0281,
          2.1238
        ],
        [
          296,
          2.0221,
          2.1286
        ],
        [
          300,
          2.0316,
          2.1396
        ],
        [
          304,
          2.0001,
          1.9587
        ],
        [
          308,
          2.0115,
          2.0273
        ],
        [
          312,
          2.0039,
          2.0338
        ],
        [
          316,
          1.9804,
          2.0289
        ],
        [
          320,
          1.9689,
          1.9376
        ],
        [
          324,
          1.9526,
          2.0792
        ],
        [
          328,
          1.9557,
          2.0354
        ],
        [
          332,
          1.9274,
          1.8784
        ],
        [
          336,
          1.9229,
          1.9492
        ],
        [
          340,
          1.9486,
          2.0505
        ],
        [
          344,
          1.9272,
          1.8139
        ],
        [
          348,
          1.93,
          1.9256
        ],
        [
          352,
          1.9371,
          1.9811
        ],
        [
          356,
          1.9134,
          1.7946
        ],
        [
          360,
          1.8793,
          1.7545
        ],
        [
          364,
          1.8589,
          1.8631
        ],
        [
          368,
          1.8502,
          1.9482
        ],
        [
          372,
          1.8503,
          1.9711
        ],
        [
          376,
          1.8501,
          1.8329
        ],
        [
          380,
          1.9077,
          1.9801
        ],
        [
          384,
          1.9048,
          1.8696
        ],
        [
          388,
          1.8817,
          1.7921
        ],
        [
          392,
          1.8741,
          1.8547
        ],
        [
          396,
          1.8617,
          1.874
        ],
        [
          400,
          1.8638,
          2.0192
        ],
        [
          404,
          1.8611,
          1.9559
        ],
        [
          408,
          1.8596,
          1.8486
        ],
        [
          412,
          1.8493,
          1.8237
        ],
        [
          416,
          1.856,
          1.8143
        ],
        [
          420,
          1.8605,
          1.9374
        ],
        [
          424,
          1.8535,
          1.9349
        ],
        [
          428,
          1.8545,
          1.8229
        ],
        [
          432,
          1.8431,
          1.8397
        ],
        [
          436,
          1.8262,
          1.6866
        ],
        [
          440,
          1.8158,
          1.8722
        ],
        [
          444,
          1.7726,
          1.6883
        ],
        [
          448,
          1.7494,
          1.7698
        ],
        [
          452,
          1.7554,
          1.7575
        ],
        [
          456,
          1.7725,
          1.7086
        ],
        [
          460,
          1.7899,
          1.7614
        ],
        [
          464,
          1.7859,
          1.6373
        ],
        [
          468,
          1.767,
          1.7267
        ],
        [
          472,
          1.749,
          1.7319
        ],
        [
          476,
          1.7224,
          1.6784
        ],
        [
          480,
          1.7227,
          1.8026
        ],
        [
          484,
          1.7331,
          1.9017
        ],
        [
          488,
          1.7223,
          1.7796
        ],
        [
          492,
          1.7446,
          1.8355
        ],
        [
          496,
          1.7642,
          1.9163
        ],
        [
          500,
          1.7659,
          1.8182
        ],
        [
          504,
          1.7569,
          1.6054
        ],
        [
          508,
          1.7261,
          1.7444
        ],
        [
          512,
          1.7064,
          1.6697
        ],
        [
          516,
          1.6775,
          1.6568
        ],
        [
          520,
          1.6435,
          1.5883
        ],
        [
          524,
          1.6505,
          1.5377
        ],
        [
          528,
          1.648,
          1.6771
        ],
        [
          532,
          1.6783,
          1.8591
        ],
        [
          536,
          1.7159,
          1.8069
        ],
        [
          540,
          1.7054,
          1.5283
        ],
        [
          544,
          1.7091,
          1.6733
        ],
        [
          548,
          1.7187,
          1.6387
        ],
        [
          552,
          1.6896,
          1.6464
        ],
        [
          556,
          1.7042,
          1.8541
        ],
        [
          560,
          1.7059,
          1.6181
        ],
        [
          564,
          1.6698,
          1.4999
        ],
        [
          568,
          1.6646,
          1.5268
        ],
        [
          572,
          1.6333,
          1.6931
        ],
        [
          576,
          1.6222,
          1.6806
        ],
        [
          580,
          1.6217,
          1.5905
        ],
        [
          584,
          1.6108,
          1.546
        ],
        [
          588,
          1.6367,
          1.741
        ],
        [
          592,
          1.6363,
          1.6674
        ],
        [
          596,
          1.6311,
          1.6213
        ],
        [
          600,
          1.637,
          1.602
        ],
        [
          604,
          1.6461,
          1.5569
        ],
        [
          608,
          1.6245,
          1.5523
        ],
        [
          612,
          1.601,
          1.5527
        ],
        [
          616,
          1.5944,
          1.6487
        ],
        [
          620,
          1.5883,
          1.5243
        ],
        [
          624,
          1.5762,
          1.5489
        ],
        [
          628,
          1.5789,
          1.4817
        ],
        [
          632,
          1.5846,
          1.559
        ],
        [
          636,
          1.5637,
          1.5531
        ],
        [
          640,
          1.5861,
          1.5397
        ],
        [
          644,
          1.5701,
          1.5431
        ],
        [
          648,
          1.5587,
          1.5024
        ],
        [
          652,
          1.5705,
          1.6744
        ],
        [
          656,
          1.547,
          1.5242
        ],
        [
          660,
          1.5537,
          1.6048
        ],
        [
          664,
          1.5584,
          1.5308
        ],
        [
          668,
          1.5416,
          1.5232
        ],
        [
          672,
          1.5356,
          1.6528
        ],
        [
          676,
          1.5377,
          1.5639
        ],
        [
          680,
          1.5199,
          1.5243
        ],
        [
          684,
          1.536,
          1.6071
        ],
        [
          688,
          1.5496,
          1.4479
        ],
        [
          692,
          1.5361,
          1.6022
        ],
        [
          696,
          1.5382,
          1.5306
        ],
        [
          700,
          1.5487,
          1.5698
        ],
        [
          704,
          1.5364,
          1.5917
        ],
        [
          708,
          1.5514,
          1.4627
        ],
        [
          712,
          1.5392,
          1.6701
        ],
        [
          716,
          1.5178,
          1.4762
        ],
        [
          720,
          1.5194,
          1.5689
        ],
        [
          724,
          1.502,
          1.4452
        ],
        [
          728,
          1.5252,
          1.7178
        ],
        [
          732,
          1.4959,
          1.4243
        ],
        [
          736,
          1.4905,
          1.4917
        ],
        [
          740,
          1.4931,
          1.6018
        ],
        [
          744,
          1.3453,
          0.8324
        ],
        [
          748,
          1.1916,
          0.8396
        ],
        [
          752,
          1.0431,
          0.8268
        ],
        [
          756,
          0.8828,
          0.8274
        ],
        [
          760,
          0.8355,
          0.8368
        ],
        [
          764,
          0.8341,
          0.8274
        ],
        [
          768,
          0.8293,
          0.8198
        ],
        [
          772,
          0.8297,
          0.8304
        ],
        [
          776,
          0.8293,
          0.8188
        ],
        [
          780,
          0.8298,
          0.8308
        ],
        [
          784,
          0.8286,
          0.8237
        ],
        [
          788,
          0.8314,
          0.8376
        ],
        [
          792,
          0.8314,
          0.8162
        ],
        [
          796,
          0.831,
          0.8209
        ],
        [
          800,
          0.8337,
          0.836
        ]
      ],
      "val": [
        [
          200,
          67.17
        ],
        [
          500,
          76.48
        ],
        [
          501,
          76.06
        ],
        [
          502,
          74.91
        ],
        [
          503,
          77.07
        ],
        [
          504,
          78.16
        ],
        [
          505,
          77.44
        ],
        [
          506,
          77.47
        ],
        [
          507,
          78.13
        ],
        [
          508,
          75.38
        ],
        [
          509,
          78.6
        ],
        [
          510,
          74.0
        ],
        [
          511,
          78.32
        ],
        [
          512,
          76.5
        ],
        [
          513,
          77.1
        ],
        [
          514,
          77.72
        ],
        [
          515,
          75.66
        ],
        [
          516,
          77.94
        ],
        [
          517,
          75.61
        ],
        [
          518,
          76.32
        ],
        [
          519,
          75.76
        ],
        [
          520,
          76.08
        ],
        [
          521,
          73.77
        ],
        [
          522,
          76.84
        ],
        [
          523,
          75.24
        ],
        [
          524,
          76.8
        ],
        [
          525,
          77.3
        ],
        [
          526,
          74.76
        ],
        [
          527,
          74.59
        ],
        [
          528,
          71.17
        ],
        [
          529,
          74.82
        ],
        [
          530,
          76.16
        ],
        [
          531,
          77.11
        ],
        [
          532,
          75.9
        ],
        [
          533,
          75.02
        ],
        [
          534,
          77.02
        ],
        [
          535,
          76.56
        ],
        [
          536,
          75.89
        ],
        [
          537,
          75.32
        ],
        [
          538,
          75.6
        ],
        [
          539,
          75.89
        ],
        [
          540,
          74.8
        ],
        [
          541,
          77.05
        ],
        [
          542,
          77.9
        ],
        [
          543,
          73.83
        ],
        [
          544,
          74.82
        ],
        [
          545,
          78.06
        ],
        [
          546,
          75.28
        ],
        [
          547,
          76.57
        ],
        [
          548,
          77.88
        ],
        [
          549,
          76.28
        ],
        [
          550,
          76.81
        ],
        [
          551,
          75.44
        ],
        [
          552,
          77.17
        ],
        [
          553,
          75.82
        ],
        [
          554,
          77.18
        ],
        [
          555,
          78.03
        ],
        [
          556,
          77.87
        ],
        [
          557,
          76.61
        ],
        [
          558,
          76.97
        ],
        [
          559,
          76.49
        ],
        [
          560,
          73.79
        ],
        [
          561,
          77.51
        ],
        [
          562,
          76.69
        ],
        [
          563,
          74.77
        ],
        [
          564,
          77.29
        ],
        [
          565,
          78.78
        ],
        [
          566,
          77.72
        ],
        [
          567,
          76.92
        ],
        [
          568,
          78.1
        ],
        [
          569,
          74.9
        ],
        [
          570,
          76.2
        ],
        [
          571,
          76.29
        ],
        [
          572,
          76.37
        ],
        [
          573,
          77.49
        ],
        [
          574,
          76.7
        ],
        [
          575,
          76.33
        ],
        [
          576,
          74.07
        ],
        [
          577,
          75.93
        ],
        [
          578,
          72.92
        ],
        [
          579,
          78.39
        ],
        [
          580,
          77.4
        ],
        [
          581,
          77.13
        ],
        [
          582,
          76.74
        ],
        [
          583,
          76.89
        ],
        [
          584,
          78.03
        ],
        [
          585,
          74.92
        ],
        [
          586,
          76.45
        ],
        [
          587,
          76.79
        ],
        [
          588,
          75.7
        ],
        [
          589,
          78.03
        ],
        [
          590,
          75.39
        ],
        [
          591,
          76.82
        ],
        [
          592,
          76.13
        ],
        [
          593,
          76.08
        ],
        [
          594,
          76.46
        ],
        [
          595,
          78.23
        ],
        [
          596,
          77.16
        ],
        [
          597,
          77.38
        ],
        [
          598,
          77.71
        ],
        [
          599,
          78.08
        ],
        [
          600,
          76.08
        ],
        [
          601,
          78.09
        ],
        [
          602,
          77.15
        ],
        [
          603,
          77.85
        ],
        [
          604,
          76.89
        ],
        [
          605,
          79.86
        ],
        [
          606,
          77.32
        ],
        [
          607,
          78.55
        ],
        [
          608,
          77.73
        ],
        [
          609,
          76.9
        ],
        [
          610,
          76.69
        ],
        [
          611,
          77.43
        ],
        [
          612,
          76.53
        ],
        [
          613,
          78.5
        ],
        [
          614,
          75.91
        ],
        [
          615,
          76.4
        ],
        [
          616,
          75.66
        ],
        [
          617,
          77.91
        ],
        [
          618,
          77.23
        ],
        [
          619,
          75.89
        ],
        [
          620,
          77.14
        ],
        [
          621,
          76.72
        ],
        [
          622,
          77.5
        ],
        [
          623,
          78.37
        ],
        [
          624,
          76.39
        ],
        [
          625,
          78.25
        ],
        [
          626,
          78.62
        ],
        [
          627,
          77.62
        ],
        [
          628,
          76.28
        ],
        [
          629,
          77.64
        ],
        [
          630,
          74.89
        ],
        [
          631,
          75.71
        ],
        [
          632,
          78.13
        ],
        [
          633,
          76.24
        ],
        [
          634,
          76.08
        ],
        [
          635,
          76.83
        ],
        [
          636,
          78.36
        ],
        [
          637,
          79.14
        ],
        [
          638,
          76.1
        ],
        [
          639,
          77.14
        ],
        [
          640,
          74.89
        ],
        [
          641,
          76.57
        ],
        [
          642,
          77.45
        ],
        [
          643,
          78.19
        ],
        [
          644,
          77.23
        ],
        [
          645,
          77.66
        ],
        [
          646,
          75.58
        ],
        [
          647,
          75.98
        ],
        [
          648,
          77.61
        ],
        [
          649,
          79.81
        ],
        [
          650,
          77.12
        ],
        [
          651,
          77.91
        ],
        [
          652,
          77.93
        ],
        [
          653,
          76.45
        ],
        [
          654,
          79.17
        ],
        [
          655,
          77.45
        ],
        [
          656,
          78.86
        ],
        [
          657,
          79.81
        ],
        [
          658,
          76.86
        ],
        [
          659,
          75.9
        ],
        [
          660,
          78.39
        ],
        [
          661,
          77.78
        ],
        [
          662,
          76.68
        ],
        [
          663,
          77.95
        ],
        [
          664,
          77.77
        ],
        [
          665,
          79.47
        ],
        [
          666,
          78.69
        ],
        [
          667,
          78.19
        ],
        [
          668,
          77.46
        ],
        [
          669,
          78.73
        ],
        [
          670,
          78.27
        ],
        [
          671,
          76.84
        ],
        [
          672,
          76.49
        ],
        [
          673,
          78.56
        ],
        [
          674,
          78.51
        ],
        [
          675,
          78.74
        ],
        [
          676,
          78.79
        ],
        [
          677,
          78.17
        ],
        [
          678,
          78.13
        ],
        [
          679,
          77.46
        ],
        [
          680,
          77.77
        ],
        [
          681,
          77.98
        ],
        [
          682,
          78.16
        ],
        [
          683,
          76.87
        ],
        [
          684,
          76.68
        ],
        [
          685,
          78.0
        ],
        [
          686,
          78.23
        ],
        [
          687,
          78.07
        ],
        [
          688,
          77.8
        ],
        [
          689,
          79.22
        ],
        [
          690,
          76.97
        ],
        [
          691,
          79.01
        ],
        [
          692,
          77.82
        ],
        [
          693,
          76.79
        ],
        [
          694,
          77.56
        ],
        [
          695,
          78.48
        ],
        [
          696,
          77.66
        ],
        [
          697,
          77.77
        ],
        [
          698,
          76.61
        ],
        [
          699,
          77.77
        ],
        [
          700,
          77.3
        ],
        [
          701,
          78.29
        ],
        [
          702,
          77.64
        ],
        [
          703,
          77.96
        ],
        [
          704,
          76.47
        ],
        [
          705,
          77.24
        ],
        [
          706,
          77.56
        ],
        [
          707,
          78.14
        ],
        [
          708,
          77.54
        ],
        [
          709,
          78.2
        ],
        [
          710,
          78.31
        ],
        [
          711,
          78.43
        ],
        [
          712,
          79.73
        ],
        [
          713,
          78.55
        ],
        [
          714,
          77.69
        ],
        [
          715,
          78.05
        ],
        [
          716,
          78.23
        ],
        [
          717,
          78.9
        ],
        [
          718,
          77.76
        ],
        [
          719,
          77.44
        ],
        [
          720,
          77.77
        ],
        [
          721,
          77.95
        ],
        [
          722,
          78.47
        ],
        [
          723,
          79.4
        ],
        [
          724,
          76.75
        ],
        [
          725,
          78.28
        ],
        [
          726,
          79.2
        ],
        [
          727,
          77.28
        ],
        [
          728,
          76.11
        ],
        [
          729,
          77.08
        ],
        [
          730,
          78.04
        ],
        [
          731,
          77.27
        ],
        [
          732,
          78.56
        ],
        [
          733,
          77.5
        ],
        [
          734,
          77.52
        ],
        [
          735,
          78.01
        ],
        [
          736,
          78.4
        ],
        [
          737,
          77.58
        ],
        [
          738,
          79.18
        ],
        [
          739,
          78.33
        ],
        [
          740,
          77.95
        ],
        [
          741,
          76.45
        ],
        [
          742,
          77.7
        ],
        [
          743,
          77.09
        ],
        [
          744,
          77.72
        ],
        [
          745,
          77.02
        ],
        [
          746,
          78.26
        ],
        [
          747,
          79.23
        ],
        [
          748,
          78.07
        ],
        [
          749,
          77.92
        ],
        [
          750,
          76.95
        ],
        [
          751,
          77.48
        ],
        [
          752,
          77.56
        ],
        [
          753,
          77.96
        ],
        [
          754,
          78.01
        ],
        [
          755,
          77.83
        ],
        [
          756,
          77.35
        ],
        [
          757,
          78.11
        ],
        [
          758,
          78.77
        ],
        [
          759,
          78.17
        ],
        [
          760,
          78.29
        ],
        [
          761,
          77.95
        ],
        [
          762,
          80.01
        ],
        [
          763,
          79.04
        ],
        [
          764,
          78.37
        ],
        [
          765,
          78.04
        ],
        [
          766,
          80.08
        ],
        [
          767,
          78.64
        ],
        [
          768,
          79.11
        ],
        [
          769,
          79.41
        ],
        [
          770,
          78.54
        ],
        [
          771,
          79.48
        ],
        [
          772,
          78.57
        ],
        [
          773,
          78.72
        ],
        [
          774,
          78.37
        ],
        [
          775,
          78.82
        ],
        [
          776,
          78.18
        ],
        [
          777,
          76.75
        ],
        [
          778,
          77.22
        ],
        [
          779,
          78.86
        ],
        [
          780,
          78.92
        ],
        [
          781,
          77.91
        ],
        [
          782,
          80.25
        ],
        [
          783,
          78.8
        ],
        [
          784,
          77.18
        ],
        [
          785,
          77.83
        ],
        [
          786,
          79.5
        ],
        [
          787,
          77.6
        ],
        [
          788,
          77.7
        ],
        [
          789,
          78.79
        ],
        [
          790,
          79.06
        ],
        [
          791,
          78.37
        ],
        [
          792,
          79.13
        ],
        [
          793,
          77.49
        ],
        [
          794,
          78.12
        ],
        [
          795,
          78.34
        ],
        [
          796,
          79.24
        ],
        [
          797,
          78.46
        ],
        [
          798,
          78.42
        ],
        [
          799,
          78.66
        ],
        [
          800,
          79.11
        ]
      ],
      "bestEpoch": 782,
      "bestBa": 80.25
    }
  ],
  "oofSummary": [
    {
      "name": "Без псевдовырезок",
      "all": 80.32,
      "std": 69.83,
      "new": 86.3
    },
    {
      "name": "С псевдовырезками",
      "all": 82.57,
      "std": 73.35,
      "new": 87.82
    },
    {
      "name": "1 вид, без поправок",
      "all": 82.25,
      "std": 73.25,
      "new": 87.08
    },
    {
      "name": "6 видов, без поправок",
      "all": 82.77,
      "std": 74.49,
      "new": 87.11
    },
    {
      "name": "Без поправки частот",
      "all": 82.7,
      "std": 74.28,
      "new": 87.15
    },
    {
      "name": "Без поправки типа объекта",
      "all": 83.64,
      "std": 75.26,
      "new": 88.14
    },
    {
      "name": "5 фолдов R18 + DN121",
      "all": 83.85,
      "std": 75.86,
      "new": 88.05
    },
    {
      "name": "3 фолда R18 + DN121",
      "all": 82.93,
      "std": 72.99,
      "new": 88.62
    },
    {
      "name": "Добавить 144 px (25%)",
      "all": 83.43,
      "std": 74.32,
      "new": 88.44
    },
    {
      "name": "Добавить центр 96 px (25%)",
      "all": 83.73,
      "std": 75.31,
      "new": 88.23
    },
    {
      "name": "Косинусные центры",
      "all": 82.19,
      "std": 72.86,
      "new": 87.29
    },
    {
      "name": "5 фолдов R18 + DN121 (Раунд 3)",
      "all": 84.09,
      "std": 74.57,
      "new": 89.5
    }
  ],
  "negAlts": [
    {
      "label": "Добавить 144 px (25%)",
      "ba": 83.43,
      "diff": -0.42,
      "desc": "Повышенное разрешение должно было улучшить видимость мелких деталей."
    },
    {
      "label": "Добавить центр 96 px (25%)",
      "ba": 83.73,
      "diff": -0.12,
      "desc": "Центральная вырезка должна была уменьшить влияние фона букета."
    },
    {
      "label": "Косинусные центры",
      "ba": 82.19,
      "diff": -1.66,
      "desc": "Замена линейного классификатора на косинусную близость к центрам классов."
    }
  ],
  "pseudoStats": [
    {
      "scheme": 3,
      "fold": 0,
      "crops": 2475,
      "bouquets": 717,
      "conf": 0.768
    },
    {
      "scheme": 3,
      "fold": 1,
      "crops": 2315,
      "bouquets": 697,
      "conf": 0.757
    },
    {
      "scheme": 3,
      "fold": 2,
      "crops": 2362,
      "bouquets": 699,
      "conf": 0.746
    },
    {
      "scheme": 5,
      "fold": 0,
      "crops": 2679,
      "bouquets": 794,
      "conf": 0.739
    },
    {
      "scheme": 5,
      "fold": 1,
      "crops": 4370,
      "bouquets": 959,
      "conf": 0.771
    },
    {
      "scheme": 5,
      "fold": 2,
      "crops": 4007,
      "bouquets": 938,
      "conf": 0.833
    },
    {
      "scheme": 5,
      "fold": 3,
      "crops": 4693,
      "bouquets": 1000,
      "conf": 0.835
    },
    {
      "scheme": 5,
      "fold": 4,
      "crops": 3026,
      "bouquets": 828,
      "conf": 0.755
    }
  ],
  "topConfusions": [
    {
      "trueId": 2,
      "trueName": "Хризантема",
      "predId": 22,
      "predName": "Краспедия",
      "count": 13
    },
    {
      "trueId": 6,
      "trueName": "Эустома",
      "predId": 4,
      "predName": "Гвоздика",
      "count": 12
    },
    {
      "trueId": 2,
      "trueName": "Хризантема",
      "predId": 3,
      "predName": "Георгин",
      "count": 12
    },
    {
      "trueId": 13,
      "trueName": "Роза",
      "predId": 11,
      "predName": "Пион",
      "count": 11
    },
    {
      "trueId": 12,
      "trueName": "Ранункулюс",
      "predId": 13,
      "predName": "Роза",
      "count": 11
    },
    {
      "trueId": 4,
      "trueName": "Гвоздика",
      "predId": 6,
      "predName": "Эустома",
      "count": 10
    },
    {
      "trueId": 6,
      "trueName": "Эустома",
      "predId": 13,
      "predName": "Роза",
      "count": 10
    },
    {
      "trueId": 13,
      "trueName": "Роза",
      "predId": 14,
      "predName": "Тюльпан",
      "count": 10
    },
    {
      "trueId": 13,
      "trueName": "Роза",
      "predId": 12,
      "predName": "Ранункулюс",
      "count": 10
    },
    {
      "trueId": 11,
      "trueName": "Пион",
      "predId": 4,
      "predName": "Гвоздика",
      "count": 9
    }
  ],
  "diagViews": [
    {
      "view": "base",
      "allBa": 82.81,
      "stdBa": 73.59,
      "newBa": 87.91,
      "allFlip": 0.0,
      "testFlip": 0.0,
      "fixed": 0,
      "broken": 0
    },
    {
      "view": "edge",
      "allBa": 80.82,
      "stdBa": 71.15,
      "newBa": 86.33,
      "allFlip": 10.6,
      "testFlip": 12.9,
      "fixed": 84,
      "broken": 156
    },
    {
      "view": "halfcolor",
      "allBa": 79.47,
      "stdBa": 70.54,
      "newBa": 84.62,
      "allFlip": 11.4,
      "testFlip": 13.4,
      "fixed": 71,
      "broken": 184
    },
    {
      "view": "dark",
      "allBa": 82.85,
      "stdBa": 73.57,
      "newBa": 88.0,
      "allFlip": 4.0,
      "testFlip": 5.1,
      "fixed": 40,
      "broken": 45
    },
    {
      "view": "light",
      "allBa": 81.88,
      "stdBa": 72.71,
      "newBa": 86.86,
      "allFlip": 6.1,
      "testFlip": 8.0,
      "fixed": 50,
      "broken": 86
    },
    {
      "view": "center",
      "allBa": 52.69,
      "stdBa": 42.34,
      "newBa": 58.52,
      "allFlip": 47.9,
      "testFlip": 50.0,
      "fixed": 58,
      "broken": 1217
    },
    {
      "view": "gray",
      "allBa": 47.46,
      "stdBa": 39.1,
      "newBa": 52.33,
      "allFlip": 48.4,
      "testFlip": 50.9,
      "fixed": 78,
      "broken": 1201
    }
  ],
  "specimens": {
    "rosa": "assets/crop_rosa.jpg",
    "dahlia": "assets/crop_dahlia.jpg",
    "protea": "assets/crop_protea.jpg",
    "zantedeschia": "assets/crop_zantedeschia.jpg",
    "eustoma": "assets/crop_eustoma.jpg",
    "hydrangea": "assets/crop_hydrangea.jpg",
    "ranunculus": "assets/crop_ranunculus.jpg",
    "alstroemeria": "assets/crop_alstroemeria.jpg",
    "paeonia": "assets/crop_paeonia.jpg",
    "anemone": "assets/crop_anemone.jpg",
    "gerbera": "assets/crop_gerbera.jpg",
    "craspedia": "assets/crop_craspedia.jpg",
    "chrysanthemum": "assets/crop_chrysanthemum.jpg",
    "dianthus": "assets/crop_dianthus.jpg",
    "tulipa": "assets/crop_tulipa.jpg"
  },
  "bouquets": [
    {
      "file": "assets/bouquet_0.jpg",
      "id": "bqt_003b51fda283ac55",
      "width": 1000,
      "height": 1000,
      "arrangement": "mixed",
      "labels": [
        "rosa",
        "anthurium",
        "zantedeschia",
        "eryngium"
      ]
    },
    {
      "file": "assets/bouquet_1.jpg",
      "id": "bqt_015023e217ca2911",
      "width": 1200,
      "height": 800,
      "arrangement": "mixed",
      "labels": [
        "eucalyptus",
        "eustoma",
        "rosa"
      ]
    }
  ],
  "pseudoExamples": [
    "assets/pseudo_0.jpg",
    "assets/pseudo_1.jpg",
    "assets/pseudo_2.jpg",
    "assets/pseudo_3.jpg"
  ],
  "submissions": [
    {
      "id": "r3-3f",
      "title": "3 фолда R18 + DN121 (Раунд 3)",
      "publicBa": null,
      "oofSymmetric": 82.12,
      "note": "Лучший итоговый результат на приватном тесте (81,26%)."
    },
    {
      "id": "5f-base",
      "title": "5 фолдов R18 (60%) + DN121 (40%)",
      "publicBa": 80.34,
      "oofSymmetric": 83.85,
      "note": "75,86% на standard и 88,05% на new_bouquet; основная 5-фолдовая схема."
    },
    {
      "id": "diverse",
      "title": "Разнообразный ансамбль раундов",
      "publicBa": null,
      "oofSymmetric": 84.25,
      "note": "Объединение моделей разных раундов; на приватном тесте 80,85%."
    }
  ],
  "pretrainExperiment": [
    {
      "label": "Собственный претрейн (BN пересчитан)",
      "ba": 75.54
    },
    {
      "label": "Дообучение со старой головой, 640 шагов",
      "ba": 76.15
    },
    {
      "label": "Дообучение с новой головой, 640 шагов",
      "ba": 78.16
    },
    {
      "label": "5-фолдовый ансамбль (те же 687 Id)",
      "ba": 82.91
    },
    {
      "label": "Ансамбль + 20% дообученной сети",
      "ba": 82.11
    }
  ],
  "foldSplits": {
    "5": [
      {
        "fold": 0,
        "stdCount": 283,
        "newCount": 404,
        "totalCount": 687,
        "bouquets": 260
      },
      {
        "fold": 1,
        "stdCount": 290,
        "newCount": 396,
        "totalCount": 686,
        "bouquets": 270
      },
      {
        "fold": 2,
        "stdCount": 291,
        "newCount": 395,
        "totalCount": 686,
        "bouquets": 267
      },
      {
        "fold": 3,
        "stdCount": 270,
        "newCount": 416,
        "totalCount": 686,
        "bouquets": 264
      },
      {
        "fold": 4,
        "stdCount": 293,
        "newCount": 393,
        "totalCount": 686,
        "bouquets": 270
      }
    ],
    "3": [
      {
        "fold": 0,
        "stdCount": 477,
        "newCount": 667,
        "totalCount": 1144,
        "bouquets": 439
      },
      {
        "fold": 1,
        "stdCount": 476,
        "newCount": 668,
        "totalCount": 1144,
        "bouquets": 447
      },
      {
        "fold": 2,
        "stdCount": 474,
        "newCount": 669,
        "totalCount": 1143,
        "bouquets": 445
      }
    ]
  },
  "tauSweep": [
    {
      "tau": 0.0,
      "ba": 82.7,
      "acc": 82.72,
      "fixed": 0,
      "broken": 0,
      "rec": {
        "23": 87.9,
        "25": 64.7,
        "22": 84.8,
        "12": 71.9,
        "0": 72.3,
        "6": 70.4,
        "4": 84.0,
        "13": 86.0
      }
    },
    {
      "tau": 0.05,
      "ba": 82.79,
      "acc": 82.75,
      "fixed": 4,
      "broken": 3,
      "rec": {
        "23": 87.9,
        "25": 66.2,
        "22": 84.8,
        "12": 72.9,
        "0": 72.3,
        "6": 69.9,
        "4": 84.0,
        "13": 86.0
      }
    },
    {
      "tau": 0.1,
      "ba": 82.8,
      "acc": 82.72,
      "fixed": 6,
      "broken": 6,
      "rec": {
        "23": 87.9,
        "25": 66.2,
        "22": 84.8,
        "12": 72.9,
        "0": 72.3,
        "6": 70.4,
        "4": 84.0,
        "13": 85.8
      }
    },
    {
      "tau": 0.15,
      "ba": 83.0,
      "acc": 82.83,
      "fixed": 11,
      "broken": 7,
      "rec": {
        "23": 89.7,
        "25": 66.2,
        "22": 86.4,
        "12": 72.9,
        "0": 72.3,
        "6": 70.4,
        "4": 84.0,
        "13": 85.6
      }
    },
    {
      "tau": 0.2,
      "ba": 83.34,
      "acc": 83.04,
      "fixed": 19,
      "broken": 8,
      "rec": {
        "23": 89.7,
        "25": 67.6,
        "22": 87.9,
        "12": 74.0,
        "0": 72.3,
        "6": 70.4,
        "4": 83.5,
        "13": 85.6
      }
    },
    {
      "tau": 0.25,
      "ba": 83.38,
      "acc": 82.98,
      "fixed": 23,
      "broken": 14,
      "rec": {
        "23": 89.7,
        "25": 67.6,
        "22": 87.9,
        "12": 75.0,
        "0": 73.3,
        "6": 69.9,
        "4": 83.5,
        "13": 85.2
      }
    },
    {
      "tau": 0.3,
      "ba": 83.43,
      "acc": 82.98,
      "fixed": 27,
      "broken": 18,
      "rec": {
        "23": 89.7,
        "25": 67.6,
        "22": 87.9,
        "12": 75.0,
        "0": 73.3,
        "6": 70.4,
        "4": 82.7,
        "13": 85.2
      }
    },
    {
      "tau": 0.35,
      "ba": 83.44,
      "acc": 82.86,
      "fixed": 30,
      "broken": 25,
      "rec": {
        "23": 89.7,
        "25": 69.1,
        "22": 87.9,
        "12": 76.0,
        "0": 73.3,
        "6": 68.8,
        "4": 82.3,
        "13": 84.9
      }
    },
    {
      "tau": 0.4,
      "ba": 83.5,
      "acc": 82.95,
      "fixed": 33,
      "broken": 25,
      "rec": {
        "23": 89.7,
        "25": 69.1,
        "22": 87.9,
        "12": 76.0,
        "0": 73.3,
        "6": 69.4,
        "4": 82.3,
        "13": 84.9
      }
    },
    {
      "tau": 0.45,
      "ba": 83.6,
      "acc": 82.92,
      "fixed": 37,
      "broken": 30,
      "rec": {
        "23": 89.7,
        "25": 70.6,
        "22": 87.9,
        "12": 76.0,
        "0": 73.3,
        "6": 68.8,
        "4": 81.9,
        "13": 84.9
      }
    },
    {
      "tau": 0.5,
      "ba": 83.69,
      "acc": 82.92,
      "fixed": 40,
      "broken": 33,
      "rec": {
        "23": 89.7,
        "25": 70.6,
        "22": 87.9,
        "12": 76.0,
        "0": 73.3,
        "6": 68.8,
        "4": 81.5,
        "13": 84.5
      }
    },
    {
      "tau": 0.55,
      "ba": 83.74,
      "acc": 82.86,
      "fixed": 42,
      "broken": 37,
      "rec": {
        "23": 91.4,
        "25": 70.6,
        "22": 89.4,
        "12": 76.0,
        "0": 73.3,
        "6": 68.8,
        "4": 81.1,
        "13": 84.5
      }
    },
    {
      "tau": 0.6,
      "ba": 83.7,
      "acc": 82.75,
      "fixed": 42,
      "broken": 41,
      "rec": {
        "23": 91.4,
        "25": 70.6,
        "22": 89.4,
        "12": 76.0,
        "0": 73.3,
        "6": 68.3,
        "4": 81.1,
        "13": 84.1
      }
    },
    {
      "tau": 0.65,
      "ba": 83.65,
      "acc": 82.63,
      "fixed": 43,
      "broken": 46,
      "rec": {
        "23": 91.4,
        "25": 70.6,
        "22": 89.4,
        "12": 76.0,
        "0": 73.3,
        "6": 68.8,
        "4": 80.2,
        "13": 83.9
      }
    },
    {
      "tau": 0.7,
      "ba": 83.62,
      "acc": 82.48,
      "fixed": 44,
      "broken": 52,
      "rec": {
        "23": 91.4,
        "25": 70.6,
        "22": 89.4,
        "12": 76.0,
        "0": 73.3,
        "6": 68.8,
        "4": 79.8,
        "13": 83.0
      }
    },
    {
      "tau": 0.75,
      "ba": 83.7,
      "acc": 82.42,
      "fixed": 48,
      "broken": 58,
      "rec": {
        "23": 91.4,
        "25": 72.1,
        "22": 89.4,
        "12": 76.0,
        "0": 74.3,
        "6": 68.3,
        "4": 79.8,
        "13": 82.2
      }
    },
    {
      "tau": 0.8,
      "ba": 83.67,
      "acc": 82.28,
      "fixed": 49,
      "broken": 64,
      "rec": {
        "23": 91.4,
        "25": 72.1,
        "22": 90.9,
        "12": 76.0,
        "0": 74.3,
        "6": 67.7,
        "4": 79.8,
        "13": 81.5
      }
    },
    {
      "tau": 0.85,
      "ba": 83.8,
      "acc": 82.34,
      "fixed": 54,
      "broken": 67,
      "rec": {
        "23": 93.1,
        "25": 72.1,
        "22": 90.9,
        "12": 77.1,
        "0": 74.3,
        "6": 67.7,
        "4": 79.8,
        "13": 81.5
      }
    },
    {
      "tau": 0.875,
      "ba": 83.85,
      "acc": 82.31,
      "fixed": 56,
      "broken": 70,
      "rec": {
        "23": 93.1,
        "25": 72.1,
        "22": 90.9,
        "12": 77.1,
        "0": 74.3,
        "6": 67.7,
        "4": 79.8,
        "13": 80.9
      }
    },
    {
      "tau": 0.9,
      "ba": 83.84,
      "acc": 82.28,
      "fixed": 56,
      "broken": 71,
      "rec": {
        "23": 93.1,
        "25": 72.1,
        "22": 90.9,
        "12": 77.1,
        "0": 74.3,
        "6": 67.7,
        "4": 79.8,
        "13": 80.6
      }
    },
    {
      "tau": 0.95,
      "ba": 83.79,
      "acc": 82.13,
      "fixed": 56,
      "broken": 76,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 90.9,
        "12": 77.1,
        "0": 74.3,
        "6": 67.7,
        "4": 79.4,
        "13": 80.2
      }
    },
    {
      "tau": 1.0,
      "ba": 83.63,
      "acc": 81.87,
      "fixed": 57,
      "broken": 86,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 90.9,
        "12": 77.1,
        "0": 74.3,
        "6": 67.2,
        "4": 79.0,
        "13": 79.8
      }
    },
    {
      "tau": 1.05,
      "ba": 83.6,
      "acc": 81.78,
      "fixed": 58,
      "broken": 90,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 90.9,
        "12": 78.1,
        "0": 74.3,
        "6": 67.2,
        "4": 79.0,
        "13": 79.4
      }
    },
    {
      "tau": 1.1,
      "ba": 83.66,
      "acc": 81.75,
      "fixed": 62,
      "broken": 95,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 92.4,
        "12": 78.1,
        "0": 73.3,
        "6": 67.2,
        "4": 79.0,
        "13": 79.1
      }
    },
    {
      "tau": 1.15,
      "ba": 83.72,
      "acc": 81.7,
      "fixed": 65,
      "broken": 100,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 93.9,
        "12": 78.1,
        "0": 73.3,
        "6": 67.2,
        "4": 78.6,
        "13": 78.5
      }
    },
    {
      "tau": 1.2,
      "ba": 83.59,
      "acc": 81.4,
      "fixed": 65,
      "broken": 110,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 93.9,
        "12": 78.1,
        "0": 73.3,
        "6": 66.7,
        "4": 78.2,
        "13": 77.4
      }
    },
    {
      "tau": 1.25,
      "ba": 83.5,
      "acc": 81.17,
      "fixed": 64,
      "broken": 117,
      "rec": {
        "23": 93.1,
        "25": 73.5,
        "22": 93.9,
        "12": 78.1,
        "0": 73.3,
        "6": 66.7,
        "4": 77.4,
        "13": 76.6
      }
    }
  ],
  "round3": {
    "scheme": 5,
    "r2PseudoTotal": 18775,
    "r3PseudoTotal": 57750,
    "r2Folds": [
      {
        "fold": 0,
        "crops": 2679,
        "conf": 0.739,
        "minCls": 18
      },
      {
        "fold": 1,
        "crops": 4370,
        "conf": 0.771,
        "minCls": 46
      },
      {
        "fold": 2,
        "crops": 4007,
        "conf": 0.833,
        "minCls": 40
      },
      {
        "fold": 3,
        "crops": 4693,
        "conf": 0.835,
        "minCls": 70
      },
      {
        "fold": 4,
        "crops": 3026,
        "conf": 0.755,
        "minCls": 13
      }
    ],
    "r3Folds": [
      {
        "fold": 0,
        "crops": 11217,
        "conf": 0.811,
        "minCls": 139
      },
      {
        "fold": 1,
        "crops": 11772,
        "conf": 0.858,
        "minCls": 158
      },
      {
        "fold": 2,
        "crops": 11642,
        "conf": 0.859,
        "minCls": 149
      },
      {
        "fold": 3,
        "crops": 12014,
        "conf": 0.854,
        "minCls": 201
      },
      {
        "fold": 4,
        "crops": 11105,
        "conf": 0.843,
        "minCls": 105
      }
    ],
    "singleModels": {
      "r18": {
        "r2": 81.19,
        "r3": 82.06,
        "r2Folds": {
          "0": 81.41,
          "1": 83.35,
          "2": 80.92,
          "3": 82.75,
          "4": 77.52
        },
        "r3Folds": {
          "0": 82.19,
          "1": 84.25,
          "2": 81.25,
          "3": 83.24,
          "4": 79.36
        }
      },
      "dn121": {
        "r2": 81.3,
        "r3": 82.45,
        "r2Folds": {
          "0": 80.25,
          "1": 82.73,
          "2": 81.91,
          "3": 82.96,
          "4": 78.66
        },
        "r3Folds": {
          "0": 82.6,
          "1": 84.82,
          "2": 81.11,
          "3": 83.58,
          "4": 80.15
        }
      }
    },
    "ensembles": {
      "np": {
        "la": 80.32,
        "std": 69.83,
        "new": 86.3,
        "folds": [
          81.69,
          80.77,
          78.72,
          83.12,
          77.5
        ]
      },
      "r2": {
        "la": 83.85,
        "std": 75.86,
        "new": 88.05,
        "folds": [
          84.25,
          87.04,
          82.96,
          84.26,
          81.02
        ]
      },
      "r3": {
        "raw": 83.42,
        "la": 84.09,
        "std": 74.57,
        "new": 89.5,
        "folds": [
          84.54,
          86.14,
          83.34,
          84.31,
          82.24
        ]
      }
    },
    "pairedR2ToR3": {
      "fixed": 99,
      "broken": 97,
      "ciLo": -0.63,
      "ciHi": 1.14
    },
    "perClass": [
      {
        "id": 0,
        "name": "Альстромерия",
        "r2Pseudo": 321,
        "r3Pseudo": 1315,
        "pseudoDelta": 994,
        "recNp": 72.3,
        "recR2": 74.3,
        "recR3": 75.2,
        "recDelta": 1.0
      },
      {
        "id": 1,
        "name": "Антирринум",
        "r2Pseudo": 780,
        "r3Pseudo": 2201,
        "pseudoDelta": 1421,
        "recNp": 76.7,
        "recR2": 77.8,
        "recR3": 80.0,
        "recDelta": 2.2
      },
      {
        "id": 2,
        "name": "Хризантема",
        "r2Pseudo": 1200,
        "r3Pseudo": 2750,
        "pseudoDelta": 1550,
        "recNp": 71.4,
        "recR2": 75.6,
        "recR3": 74.6,
        "recDelta": -0.9
      },
      {
        "id": 3,
        "name": "Георгин",
        "r2Pseudo": 685,
        "r3Pseudo": 1971,
        "pseudoDelta": 1286,
        "recNp": 82.8,
        "recR2": 88.9,
        "recR3": 88.9,
        "recDelta": 0.0
      },
      {
        "id": 4,
        "name": "Гвоздика",
        "r2Pseudo": 691,
        "r3Pseudo": 2666,
        "pseudoDelta": 1975,
        "recNp": 74.1,
        "recR2": 79.8,
        "recR3": 80.2,
        "recDelta": 0.4
      },
      {
        "id": 5,
        "name": "Эвкалипт",
        "r2Pseudo": 1200,
        "r3Pseudo": 2750,
        "pseudoDelta": 1550,
        "recNp": 86.3,
        "recR2": 88.2,
        "recR3": 87.3,
        "recDelta": -1.0
      },
      {
        "id": 6,
        "name": "Эустома",
        "r2Pseudo": 421,
        "r3Pseudo": 1915,
        "pseudoDelta": 1494,
        "recNp": 67.2,
        "recR2": 67.7,
        "recR3": 68.8,
        "recDelta": 1.1
      },
      {
        "id": 7,
        "name": "Гортензия",
        "r2Pseudo": 1056,
        "r3Pseudo": 2750,
        "pseudoDelta": 1694,
        "recNp": 79.7,
        "recR2": 83.9,
        "recR3": 79.7,
        "recDelta": -4.2
      },
      {
        "id": 8,
        "name": "Лагурус",
        "r2Pseudo": 711,
        "r3Pseudo": 2190,
        "pseudoDelta": 1479,
        "recNp": 86.1,
        "recR2": 89.9,
        "recR3": 89.9,
        "recDelta": 0.0
      },
      {
        "id": 9,
        "name": "Лимониум",
        "r2Pseudo": 522,
        "r3Pseudo": 1720,
        "pseudoDelta": 1198,
        "recNp": 70.8,
        "recR2": 76.4,
        "recR3": 76.4,
        "recDelta": 0.0
      },
      {
        "id": 10,
        "name": "Нерине",
        "r2Pseudo": 389,
        "r3Pseudo": 1195,
        "pseudoDelta": 806,
        "recNp": 91.2,
        "recR2": 91.2,
        "recR3": 94.1,
        "recDelta": 2.9
      },
      {
        "id": 11,
        "name": "Пион",
        "r2Pseudo": 399,
        "r3Pseudo": 1976,
        "pseudoDelta": 1577,
        "recNp": 68.7,
        "recR2": 74.8,
        "recR3": 78.3,
        "recDelta": 3.5
      },
      {
        "id": 12,
        "name": "Ранункулюс",
        "r2Pseudo": 242,
        "r3Pseudo": 956,
        "pseudoDelta": 714,
        "recNp": 76.0,
        "recR2": 77.1,
        "recR3": 80.2,
        "recDelta": 3.1
      },
      {
        "id": 13,
        "name": "Роза",
        "r2Pseudo": 1191,
        "r3Pseudo": 2750,
        "pseudoDelta": 1559,
        "recNp": 77.2,
        "recR2": 80.9,
        "recR3": 79.8,
        "recDelta": -1.1
      },
      {
        "id": 14,
        "name": "Тюльпан",
        "r2Pseudo": 621,
        "r3Pseudo": 2750,
        "pseudoDelta": 2129,
        "recNp": 73.6,
        "recR2": 76.9,
        "recR3": 79.3,
        "recDelta": 2.5
      },
      {
        "id": 15,
        "name": "Гербера",
        "r2Pseudo": 644,
        "r3Pseudo": 2072,
        "pseudoDelta": 1428,
        "recNp": 94.6,
        "recR2": 96.4,
        "recR3": 96.4,
        "recDelta": 0.0
      },
      {
        "id": 16,
        "name": "Подсолнух",
        "r2Pseudo": 897,
        "r3Pseudo": 2459,
        "pseudoDelta": 1562,
        "recNp": 98.6,
        "recR2": 95.7,
        "recR3": 97.1,
        "recDelta": 1.4
      },
      {
        "id": 17,
        "name": "Лилия",
        "r2Pseudo": 874,
        "r3Pseudo": 2621,
        "pseudoDelta": 1747,
        "recNp": 79.8,
        "recR2": 85.1,
        "recR3": 80.9,
        "recDelta": -4.3
      },
      {
        "id": 18,
        "name": "Дельфиниум",
        "r2Pseudo": 774,
        "r3Pseudo": 2396,
        "pseudoDelta": 1622,
        "recNp": 73.9,
        "recR2": 80.7,
        "recR3": 84.1,
        "recDelta": 3.4
      },
      {
        "id": 19,
        "name": "Маттиола",
        "r2Pseudo": 300,
        "r3Pseudo": 1393,
        "pseudoDelta": 1093,
        "recNp": 72.6,
        "recR2": 75.0,
        "recR3": 77.4,
        "recDelta": 2.4
      },
      {
        "id": 20,
        "name": "Гипсофила",
        "r2Pseudo": 909,
        "r3Pseudo": 2336,
        "pseudoDelta": 1427,
        "recNp": 75.0,
        "recR2": 76.4,
        "recR3": 81.9,
        "recDelta": 5.6
      },
      {
        "id": 21,
        "name": "Хлопок",
        "r2Pseudo": 336,
        "r3Pseudo": 1065,
        "pseudoDelta": 729,
        "recNp": 91.8,
        "recR2": 98.4,
        "recR3": 93.4,
        "recDelta": -4.9
      },
      {
        "id": 22,
        "name": "Краспедия",
        "r2Pseudo": 409,
        "r3Pseudo": 1369,
        "pseudoDelta": 960,
        "recNp": 84.8,
        "recR2": 90.9,
        "recR3": 89.4,
        "recDelta": -1.5
      },
      {
        "id": 23,
        "name": "Протея",
        "r2Pseudo": 348,
        "r3Pseudo": 1472,
        "pseudoDelta": 1124,
        "recNp": 87.9,
        "recR2": 93.1,
        "recR3": 91.4,
        "recDelta": -1.7
      },
      {
        "id": 24,
        "name": "Антуриум",
        "r2Pseudo": 364,
        "r3Pseudo": 1146,
        "pseudoDelta": 782,
        "recNp": 78.6,
        "recR2": 85.7,
        "recR3": 82.9,
        "recDelta": -2.9
      },
      {
        "id": 25,
        "name": "Калла",
        "r2Pseudo": 227,
        "r3Pseudo": 865,
        "pseudoDelta": 638,
        "recNp": 69.1,
        "recR2": 72.1,
        "recR3": 69.1,
        "recDelta": -2.9
      },
      {
        "id": 26,
        "name": "Гиперикум",
        "r2Pseudo": 474,
        "r3Pseudo": 1583,
        "pseudoDelta": 1109,
        "recNp": 90.4,
        "recR2": 94.0,
        "recR3": 94.0,
        "recDelta": 0.0
      },
      {
        "id": 27,
        "name": "Нарцисс",
        "r2Pseudo": 536,
        "r3Pseudo": 1534,
        "pseudoDelta": 998,
        "recNp": 75.0,
        "recR2": 82.4,
        "recR3": 86.8,
        "recDelta": 4.4
      },
      {
        "id": 28,
        "name": "Анемона",
        "r2Pseudo": 833,
        "r3Pseudo": 2249,
        "pseudoDelta": 1416,
        "recNp": 89.9,
        "recR2": 91.1,
        "recR3": 89.9,
        "recDelta": -1.3
      },
      {
        "id": 29,
        "name": "Эрингиум",
        "r2Pseudo": 421,
        "r3Pseudo": 1335,
        "pseudoDelta": 914,
        "recNp": 93.8,
        "recR2": 95.3,
        "recR3": 95.3,
        "recDelta": 0.0
      }
    ],
    "privateTestBest": 81.26,
    "privateTestDiverse": 80.85,
    "publicTestBestR3": 79.23
  },
  "bouquetDemo": [
    {
      "bouquetId": "bqt_2ff928a866277d95",
      "img": "assets/bouquet_0.jpg",
      "allowedIds": [
        2,
        4,
        6,
        13,
        19,
        20
      ],
      "allowedNames": [
        "Хризантема",
        "Гвоздика",
        "Эустома",
        "Роза",
        "Маттиола",
        "Гипсофила"
      ],
      "totalScored": 44,
      "boxes": [
        {
          "x": 78.2,
          "y": 101.5,
          "w": 72.9,
          "h": 62.4,
          "predId": 2,
          "predName": "Хризантема",
          "rawConf": 0.92,
          "allowedConf": 0.984,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.96
            },
            {
              "teacher": "R18 #2",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.95
            },
            {
              "teacher": "DN121 #1",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.92
            },
            {
              "teacher": "DN121 #2",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.84
            }
          ],
          "top3": [
            {
              "id": 2,
              "name": "Хризантема",
              "p": 0.92
            },
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.004
            },
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.004
            }
          ],
          "id": 0
        },
        {
          "x": 162.8,
          "y": 186.1,
          "w": 30.9,
          "h": 31.5,
          "predId": 20,
          "predName": "Гипсофила",
          "rawConf": 0.891,
          "allowedConf": 0.981,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.95
            },
            {
              "teacher": "R18 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.9
            },
            {
              "teacher": "DN121 #1",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.91
            },
            {
              "teacher": "DN121 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.8
            }
          ],
          "top3": [
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.891
            },
            {
              "id": 26,
              "name": "Гиперикум",
              "p": 0.006
            },
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.006
            }
          ],
          "id": 1
        },
        {
          "x": 198.9,
          "y": 106.8,
          "w": 49.6,
          "h": 38.5,
          "predId": 13,
          "predName": "Роза",
          "rawConf": 0.882,
          "allowedConf": 0.97,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.95
            },
            {
              "teacher": "R18 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.94
            },
            {
              "teacher": "DN121 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.89
            },
            {
              "teacher": "DN121 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.75
            }
          ],
          "top3": [
            {
              "id": 13,
              "name": "Роза",
              "p": 0.882
            },
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.008
            },
            {
              "id": 6,
              "name": "Эустома",
              "p": 0.006
            }
          ],
          "id": 2
        },
        {
          "x": 156.3,
          "y": 98.0,
          "w": 33.8,
          "h": 25.1,
          "predId": 6,
          "predName": "Эустома",
          "rawConf": 0.882,
          "allowedConf": 0.972,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эустома",
              "agree": true,
              "p": 0.9
            },
            {
              "teacher": "R18 #2",
              "predName": "Эустома",
              "agree": true,
              "p": 0.94
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эустома",
              "agree": true,
              "p": 0.88
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эустома",
              "agree": true,
              "p": 0.82
            }
          ],
          "top3": [
            {
              "id": 6,
              "name": "Эустома",
              "p": 0.882
            },
            {
              "id": 4,
              "name": "Гвоздика",
              "p": 0.007
            },
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.006
            }
          ],
          "id": 3
        },
        {
          "x": 204.8,
          "y": 110.2,
          "w": 49.6,
          "h": 38.5,
          "predId": 13,
          "predName": "Роза",
          "rawConf": 0.74,
          "allowedConf": 0.921,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.76
            },
            {
              "teacher": "R18 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.64
            },
            {
              "teacher": "DN121 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.88
            },
            {
              "teacher": "DN121 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.68
            }
          ],
          "top3": [
            {
              "id": 13,
              "name": "Роза",
              "p": 0.74
            },
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.034
            },
            {
              "id": 18,
              "name": "Дельфиниум",
              "p": 0.015
            }
          ],
          "id": 4
        },
        {
          "x": 24.5,
          "y": 10.5,
          "w": 77.0,
          "h": 99.2,
          "predId": 5,
          "predName": "Эвкалипт",
          "rawConf": 0.326,
          "allowedConf": 1.0,
          "inComp": false,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.15
            },
            {
              "teacher": "R18 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.23
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.72
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.21
            }
          ],
          "top3": [
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.326
            },
            {
              "id": 18,
              "name": "Дельфиниум",
              "p": 0.071
            },
            {
              "id": 1,
              "name": "Антирринум",
              "p": 0.057
            }
          ],
          "id": 5
        },
        {
          "x": 222.2,
          "y": 194.2,
          "w": 23.3,
          "h": 16.9,
          "predId": 5,
          "predName": "Эвкалипт",
          "rawConf": 0.304,
          "allowedConf": 1.0,
          "inComp": false,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.15
            },
            {
              "teacher": "R18 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.09
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.67
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.3
            }
          ],
          "top3": [
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.304
            },
            {
              "id": 1,
              "name": "Антирринум",
              "p": 0.084
            },
            {
              "id": 22,
              "name": "Краспедия",
              "p": 0.072
            }
          ],
          "id": 6
        },
        {
          "x": 181.4,
          "y": 2.9,
          "w": 93.3,
          "h": 85.2,
          "predId": 5,
          "predName": "Эвкалипт",
          "rawConf": 0.294,
          "allowedConf": 1.0,
          "inComp": false,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.1
            },
            {
              "teacher": "R18 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.11
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.67
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.31
            }
          ],
          "top3": [
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.294
            },
            {
              "id": 1,
              "name": "Антирринум",
              "p": 0.069
            },
            {
              "id": 17,
              "name": "Лилия",
              "p": 0.063
            }
          ],
          "id": 7
        },
        {
          "x": 129.5,
          "y": 80.5,
          "w": 61.2,
          "h": 85.2,
          "predId": 20,
          "predName": "Гипсофила",
          "rawConf": 0.266,
          "allowedConf": 0.466,
          "inComp": true,
          "votes": 1,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эустома",
              "agree": false,
              "p": 0.17
            },
            {
              "teacher": "R18 #2",
              "predName": "Эустома",
              "agree": false,
              "p": 0.22
            },
            {
              "teacher": "DN121 #1",
              "predName": "Лимониум",
              "agree": false,
              "p": 0.29
            },
            {
              "teacher": "DN121 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.42
            }
          ],
          "top3": [
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.266
            },
            {
              "id": 6,
              "name": "Эустома",
              "p": 0.156
            },
            {
              "id": 9,
              "name": "Лимониум",
              "p": 0.089
            }
          ],
          "id": 8
        },
        {
          "x": 6.4,
          "y": 117.2,
          "w": 69.4,
          "h": 57.8,
          "predId": 20,
          "predName": "Гипсофила",
          "rawConf": 0.219,
          "allowedConf": 0.53,
          "inComp": true,
          "votes": 1,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Маттиола",
              "agree": false,
              "p": 0.29
            },
            {
              "teacher": "R18 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.26
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": false,
              "p": 0.32
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эвкалипт",
              "agree": false,
              "p": 0.35
            }
          ],
          "top3": [
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.219
            },
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.196
            },
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.103
            }
          ],
          "id": 9
        },
        {
          "x": 174.4,
          "y": 83.4,
          "w": 93.9,
          "h": 68.8,
          "predId": 20,
          "predName": "Гипсофила",
          "rawConf": 0.327,
          "allowedConf": 0.453,
          "inComp": true,
          "votes": 2,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": false,
              "p": 0.48
            },
            {
              "teacher": "R18 #2",
              "predName": "Роза",
              "agree": false,
              "p": 0.25
            },
            {
              "teacher": "DN121 #1",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.53
            },
            {
              "teacher": "DN121 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.46
            }
          ],
          "top3": [
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.327
            },
            {
              "id": 13,
              "name": "Роза",
              "p": 0.302
            },
            {
              "id": 6,
              "name": "Эустома",
              "p": 0.048
            }
          ],
          "id": 10
        },
        {
          "x": 177.9,
          "y": 65.9,
          "w": 61.2,
          "h": 47.2,
          "predId": 13,
          "predName": "Роза",
          "rawConf": 0.333,
          "allowedConf": 0.612,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.22
            },
            {
              "teacher": "R18 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.18
            },
            {
              "teacher": "DN121 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.63
            },
            {
              "teacher": "DN121 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.3
            }
          ],
          "top3": [
            {
              "id": 13,
              "name": "Роза",
              "p": 0.333
            },
            {
              "id": 25,
              "name": "Калла",
              "p": 0.11
            },
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.098
            }
          ],
          "id": 11
        },
        {
          "x": 28.0,
          "y": 98.6,
          "w": 58.3,
          "h": 60.7,
          "predId": 20,
          "predName": "Гипсофила",
          "rawConf": 0.438,
          "allowedConf": 0.586,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.36
            },
            {
              "teacher": "R18 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.48
            },
            {
              "teacher": "DN121 #1",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.42
            },
            {
              "teacher": "DN121 #2",
              "predName": "Гипсофила",
              "agree": true,
              "p": 0.49
            }
          ],
          "top3": [
            {
              "id": 20,
              "name": "Гипсофила",
              "p": 0.438
            },
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.23
            },
            {
              "id": 9,
              "name": "Лимониум",
              "p": 0.036
            }
          ],
          "id": 12
        }
      ]
    },
    {
      "bouquetId": "bqt_13d0097d9c3e28e3",
      "img": "assets/bouquet_1.jpg",
      "allowedIds": [
        2,
        4,
        6,
        9,
        13,
        19
      ],
      "allowedNames": [
        "Хризантема",
        "Гвоздика",
        "Эустома",
        "Лимониум",
        "Роза",
        "Маттиола"
      ],
      "totalScored": 44,
      "boxes": [
        {
          "x": 112.6,
          "y": 39.1,
          "w": 43.8,
          "h": 70.0,
          "predId": 19,
          "predName": "Маттиола",
          "rawConf": 0.91,
          "allowedConf": 0.985,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.93
            },
            {
              "teacher": "R18 #2",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.94
            },
            {
              "teacher": "DN121 #1",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.89
            },
            {
              "teacher": "DN121 #2",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.87
            }
          ],
          "top3": [
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.91
            },
            {
              "id": 24,
              "name": "Антуриум",
              "p": 0.005
            },
            {
              "id": 23,
              "name": "Протея",
              "p": 0.004
            }
          ],
          "id": 0
        },
        {
          "x": 117.2,
          "y": 162.2,
          "w": 40.2,
          "h": 37.9,
          "predId": 4,
          "predName": "Гвоздика",
          "rawConf": 0.871,
          "allowedConf": 0.975,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Гвоздика",
              "agree": true,
              "p": 0.89
            },
            {
              "teacher": "R18 #2",
              "predName": "Гвоздика",
              "agree": true,
              "p": 0.89
            },
            {
              "teacher": "DN121 #1",
              "predName": "Гвоздика",
              "agree": true,
              "p": 0.88
            },
            {
              "teacher": "DN121 #2",
              "predName": "Гвоздика",
              "agree": true,
              "p": 0.83
            }
          ],
          "top3": [
            {
              "id": 4,
              "name": "Гвоздика",
              "p": 0.871
            },
            {
              "id": 1,
              "name": "Антирринум",
              "p": 0.006
            },
            {
              "id": 27,
              "name": "Нарцисс",
              "p": 0.006
            }
          ],
          "id": 1
        },
        {
          "x": 128.3,
          "y": 113.8,
          "w": 44.9,
          "h": 39.1,
          "predId": 13,
          "predName": "Роза",
          "rawConf": 0.834,
          "allowedConf": 0.955,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.92
            },
            {
              "teacher": "R18 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.84
            },
            {
              "teacher": "DN121 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.88
            },
            {
              "teacher": "DN121 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.7
            }
          ],
          "top3": [
            {
              "id": 13,
              "name": "Роза",
              "p": 0.834
            },
            {
              "id": 12,
              "name": "Ранункулюс",
              "p": 0.024
            },
            {
              "id": 4,
              "name": "Гвоздика",
              "p": 0.013
            }
          ],
          "id": 2
        },
        {
          "x": 67.7,
          "y": 106.2,
          "w": 29.2,
          "h": 26.2,
          "predId": 2,
          "predName": "Хризантема",
          "rawConf": 0.771,
          "allowedConf": 0.926,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.76
            },
            {
              "teacher": "R18 #2",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.76
            },
            {
              "teacher": "DN121 #1",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.83
            },
            {
              "teacher": "DN121 #2",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.73
            }
          ],
          "top3": [
            {
              "id": 2,
              "name": "Хризантема",
              "p": 0.771
            },
            {
              "id": 4,
              "name": "Гвоздика",
              "p": 0.033
            },
            {
              "id": 18,
              "name": "Дельфиниум",
              "p": 0.015
            }
          ],
          "id": 3
        },
        {
          "x": 70.6,
          "y": 108.5,
          "w": 29.2,
          "h": 26.2,
          "predId": 2,
          "predName": "Хризантема",
          "rawConf": 0.864,
          "allowedConf": 0.965,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.85
            },
            {
              "teacher": "R18 #2",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.89
            },
            {
              "teacher": "DN121 #1",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.87
            },
            {
              "teacher": "DN121 #2",
              "predName": "Хризантема",
              "agree": true,
              "p": 0.85
            }
          ],
          "top3": [
            {
              "id": 2,
              "name": "Хризантема",
              "p": 0.864
            },
            {
              "id": 18,
              "name": "Дельфиниум",
              "p": 0.01
            },
            {
              "id": 4,
              "name": "Гвоздика",
              "p": 0.008
            }
          ],
          "id": 4
        },
        {
          "x": 117.2,
          "y": 186.7,
          "w": 65.3,
          "h": 47.2,
          "predId": 5,
          "predName": "Эвкалипт",
          "rawConf": 0.451,
          "allowedConf": 1.0,
          "inComp": false,
          "votes": 2,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Лагурус",
              "agree": false,
              "p": 0.22
            },
            {
              "teacher": "R18 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.71
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.66
            },
            {
              "teacher": "DN121 #2",
              "predName": "Калла",
              "agree": false,
              "p": 0.41
            }
          ],
          "top3": [
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.451
            },
            {
              "id": 25,
              "name": "Калла",
              "p": 0.134
            },
            {
              "id": 8,
              "name": "Лагурус",
              "p": 0.072
            }
          ],
          "id": 5
        },
        {
          "x": 195.4,
          "y": 133.6,
          "w": 67.7,
          "h": 61.8,
          "predId": 5,
          "predName": "Эвкалипт",
          "rawConf": 0.443,
          "allowedConf": 1.0,
          "inComp": false,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.26
            },
            {
              "teacher": "R18 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.35
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.64
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.53
            }
          ],
          "top3": [
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.443
            },
            {
              "id": 18,
              "name": "Дельфиниум",
              "p": 0.084
            },
            {
              "id": 6,
              "name": "Эустома",
              "p": 0.072
            }
          ],
          "id": 6
        },
        {
          "x": 220.5,
          "y": 114.9,
          "w": 53.1,
          "h": 75.8,
          "predId": 5,
          "predName": "Эвкалипт",
          "rawConf": 0.44,
          "allowedConf": 1.0,
          "inComp": false,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.33
            },
            {
              "teacher": "R18 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.35
            },
            {
              "teacher": "DN121 #1",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.77
            },
            {
              "teacher": "DN121 #2",
              "predName": "Эвкалипт",
              "agree": true,
              "p": 0.32
            }
          ],
          "top3": [
            {
              "id": 5,
              "name": "Эвкалипт",
              "p": 0.44
            },
            {
              "id": 8,
              "name": "Лагурус",
              "p": 0.07
            },
            {
              "id": 1,
              "name": "Антирринум",
              "p": 0.068
            }
          ],
          "id": 7
        },
        {
          "x": 136.5,
          "y": 11.1,
          "w": 70.6,
          "h": 92.2,
          "predId": 19,
          "predName": "Маттиола",
          "rawConf": 0.241,
          "allowedConf": 0.704,
          "inComp": true,
          "votes": 2,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.31
            },
            {
              "teacher": "R18 #2",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.23
            },
            {
              "teacher": "DN121 #1",
              "predName": "Лилия",
              "agree": false,
              "p": 0.33
            },
            {
              "teacher": "DN121 #2",
              "predName": "Лилия",
              "agree": false,
              "p": 0.3
            }
          ],
          "top3": [
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.241
            },
            {
              "id": 17,
              "name": "Лилия",
              "p": 0.183
            },
            {
              "id": 21,
              "name": "Хлопок",
              "p": 0.065
            }
          ],
          "id": 8
        },
        {
          "x": 143.5,
          "y": 146.4,
          "w": 72.9,
          "h": 82.2,
          "predId": 13,
          "predName": "Роза",
          "rawConf": 0.397,
          "allowedConf": 0.696,
          "inComp": true,
          "votes": 3,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.46
            },
            {
              "teacher": "R18 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.42
            },
            {
              "teacher": "DN121 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.45
            },
            {
              "teacher": "DN121 #2",
              "predName": "Калла",
              "agree": false,
              "p": 0.33
            }
          ],
          "top3": [
            {
              "id": 13,
              "name": "Роза",
              "p": 0.397
            },
            {
              "id": 25,
              "name": "Калла",
              "p": 0.114
            },
            {
              "id": 6,
              "name": "Эустома",
              "p": 0.098
            }
          ],
          "id": 9
        },
        {
          "x": 71.8,
          "y": 192.5,
          "w": 66.5,
          "h": 44.3,
          "predId": 13,
          "predName": "Роза",
          "rawConf": 0.316,
          "allowedConf": 0.736,
          "inComp": true,
          "votes": 3,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.21
            },
            {
              "teacher": "R18 #2",
              "predName": "Тюльпан",
              "agree": false,
              "p": 0.1
            },
            {
              "teacher": "DN121 #1",
              "predName": "Роза",
              "agree": true,
              "p": 0.53
            },
            {
              "teacher": "DN121 #2",
              "predName": "Роза",
              "agree": true,
              "p": 0.44
            }
          ],
          "top3": [
            {
              "id": 13,
              "name": "Роза",
              "p": 0.316
            },
            {
              "id": 8,
              "name": "Лагурус",
              "p": 0.113
            },
            {
              "id": 14,
              "name": "Тюльпан",
              "p": 0.057
            }
          ],
          "id": 10
        },
        {
          "x": 106.8,
          "y": 58.3,
          "w": 89.2,
          "h": 60.1,
          "predId": 19,
          "predName": "Маттиола",
          "rawConf": 0.823,
          "allowedConf": 0.954,
          "inComp": true,
          "votes": 4,
          "teacherVotes": [
            {
              "teacher": "R18 #1",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.9
            },
            {
              "teacher": "R18 #2",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.83
            },
            {
              "teacher": "DN121 #1",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.84
            },
            {
              "teacher": "DN121 #2",
              "predName": "Маттиола",
              "agree": true,
              "p": 0.72
            }
          ],
          "top3": [
            {
              "id": 19,
              "name": "Маттиола",
              "p": 0.823
            },
            {
              "id": 18,
              "name": "Дельфиниум",
              "p": 0.015
            },
            {
              "id": 11,
              "name": "Пион",
              "p": 0.01
            }
          ],
          "id": 11
        }
      ]
    }
  ]
};
