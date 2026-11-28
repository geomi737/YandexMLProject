## Duplex F1

В обычной F1 micro/macro метрике ошибка на редком классе может быть скрыта за общими результатами. Это связано с тем как считается F1. Берется гармоническое Precision и Recall, а затем среднее арифметическое F1 либо по отдельным объектам (Accuracy если правильный класс для изображения только один) либо по отдельным классам, тоесть micro и macro. И в обоих случаях если модель хорошо определяет правильные классы то метрика будет высокой. В нашем же случае правильное определение нужно для **всех** классов. А это значит что частые ошибки на редких классах должны занижать метрику, причем сильно. Для этого был придуман Duplex F1.

Вместо использования среднего арифметического для получения метрики мы используем среднее гармоническое дважды.

#### Определение

Duplex F1 рассчитывается так:

$$
{dF1} = \frac{2N}{\sum_{i=1}^{N} \frac{Precision_{i} + Recall_{i}}{Precision_{i} * Recall_{i}}}
$$

Где N это количество классов

Записать это можно проще

$$
{dF1} = \frac{N}{\sum_{i=1}^{N} \frac{1}{F1_i}}
$$

### Harmonic Precision/Recall

Вместо micro/macro метрик также будет использоваться гармоническое среднее.

$$
{hR} = \frac{N}{\sum_{i=1}^{N} \frac{1}{Recall_{i}}}
$$
$$
{hP} = \frac{N}{\sum_{i=1}^{N} \frac{1}{Precision_{i}}}
$$

Идея та же что и в dF1


### Борьба с нулевыми значениями

Дабы предотвратить падение метрик до нуля при каком либо количестве ни разу не угаданных классов используем небольшой ($10^{-6}$) эпсилон.

$$
dF1_{\varepsilon} =
\frac{2N}{
\displaystyle\sum_{i=1}^{N}
\frac{Precision_i + Recall_i}{
Precision_i \cdot Recall_i
+ \frac{\varepsilon}{2}(Precision_i + Recall_i)
}
}
- \varepsilon
$$

Короткая запись:

$$
dF1_{\varepsilon} =
\frac{N}{\displaystyle\sum_{i=1}^{N}\frac{1}{F1_i + \varepsilon}}
- \varepsilon
$$

$$
hR_{\varepsilon} =
\frac{N}{\displaystyle\sum_{i=1}^{N}\frac{1}{Recall_i + \varepsilon}}
- \varepsilon
$$

$$
hP_{\varepsilon} =
\frac{N}{\displaystyle\sum_{i=1}^{N}\frac{1}{Precision_i + \varepsilon}}
- \varepsilon
$$