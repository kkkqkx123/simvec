# preload 长跑残差验证（待验证 P2）

> 输入：insert_profile 在 50k 上 `--preload/--no-preload` 未显示净胜，
> 地板漂移期（25~63ms）混杂未解耦。本轮在地板稳定期重做背靠背，
> 判定流式惩罚是否主要来自 checkpoint。

## 方法

地板稳定期（连续三次地板校准极差 <10%）做 A/B/A：
preload 开、关、开，各 batch100 全量，只认三轮一致的方向。
同步记录逐批序列 + checkpoint 标记，量化 checkpoint 窗口的 stall 份额。

## 判定

preload 开稳定胜（>15% 且 checkpoint 窗口解释残差）：preload 机制保留，
文档记为推荐。无净胜或方向 flip：流式惩罚主因判给 checkpoint 与持续负载，
preload 降为纯 IO 形态选项，不再投入。任一结论都不改引擎代码。

## 验收

三轮 verdict 至少两轮可用（非 unusable-spread）；地板校准三连记录在案；
逐批日志可还原 checkpoint 窗口。不满足即换窗口重跑。
