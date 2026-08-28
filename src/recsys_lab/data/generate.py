"""生成具有真实偏差和延迟的合成电商推荐数据。

这里不是简单地独立随机生成每一列。生成顺序是用户/商家 → 商品 → 有偏曝光 → 点击/加购/
购买 → 延迟退款和拒付，因此表之间存在可学习、也可能被错误利用的因果关系。这样才能练习
曝光偏差、标签成熟、冷启动、迟到数据和离在线一致性，而不是只在“干净玩具数据”上调模型。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys_lab.data.contracts import validate_all

CATEGORIES = np.array(
    ["electronics", "fashion", "home", "beauty", "sports", "toys", "grocery", "automotive"]
)
DEVICES = np.array(["ios", "android", "web"])
SURFACES = np.array(["home", "search", "checkout", "deals"])


@dataclass
class SyntheticCommerceGenerator:
    """基于一份配置生成相互关联、完全可复现的源表。

    ``numpy.random.Generator`` 是唯一随机源。不要在某个方法里临时调用全局 ``np.random``，
    否则相同 seed 也无法复现实验。
    """

    config: dict[str, Any]

    def __post_init__(self) -> None:
        """缓存常用配置，并把整个观察窗口统一成 UTC。"""
        self.rng = np.random.default_rng(int(self.config["seed"]))
        self.scale = self.config["scale"]
        self.data_config = self.config["data"]
        self.start = pd.Timestamp(self.data_config["start_date"], tz="UTC")
        self.end = self.start + pd.Timedelta(days=int(self.scale["days"]))

    def _ids(self, prefix: str, size: int) -> np.ndarray:
        """生成固定宽度 ID，方便日志查看和按字符串稳定排序。"""
        width = max(6, len(str(size)))
        return np.array([f"{prefix}_{i:0{width}d}" for i in range(size)], dtype=object)

    def users(self) -> pd.DataFrame:
        """生成用户实体以及用于控制行为概率的潜在属性。

        ``preferred_category`` 等字段在真实系统中通常不可直接观测；实验数据保留它们，
        便于核对模型有没有找回生成机制。更难的实验可以在训练前删除这些列。
        """
        n = int(self.scale["users"])
        markets = np.array(self.data_config["markets"])
        # 注册时间早于观察窗口，避免所有用户都被错误地当成冷启动。
        signup_days = self.rng.integers(-730, 0, size=n)
        return pd.DataFrame(
            {
                "user_id": self._ids("usr", n),
                "market": self.rng.choice(markets, n, p=self._market_weights(len(markets))),
                "signup_ts": self.start + pd.to_timedelta(signup_days, unit="D"),
                "preferred_category": self.rng.choice(CATEGORIES, n),
                # Beta 分布表达“中低价偏好者较多，极端偏好者较少”。
                "price_affinity": self.rng.beta(2.0, 3.5, n),
                "activity_segment": self.rng.choice(
                    ["new", "casual", "regular", "power"], n, p=[0.12, 0.48, 0.32, 0.08]
                ),
                "risk_score": np.clip(self.rng.beta(1.2, 14.0, n), 0, 1),
            }
        )

    def merchants(self) -> pd.DataFrame:
        """生成商家质量、风险和平台收益属性。

        质量与风险负相关但并非完全互补，避免模型用一个字段完美推断另一个字段。
        """
        n = int(self.scale["merchants"])
        markets = np.array(self.data_config["markets"])
        quality = np.clip(self.rng.normal(0.78, 0.13, n), 0.1, 0.99)
        risk_score = np.clip(1 - quality + self.rng.normal(0, 0.08, n), 0, 1)
        return pd.DataFrame(
            {
                "merchant_id": self._ids("mrc", n),
                "market": self.rng.choice(markets, n, p=self._market_weights(len(markets))),
                "vertical": self.rng.choice(CATEGORIES, n),
                "quality_score": quality.round(5),
                "risk_band": pd.cut(
                    risk_score, [-0.01, 0.2, 0.5, 1.0], labels=["low", "medium", "high"]
                ).astype(str),
                "margin_rate": np.clip(self.rng.normal(0.12, 0.05, n), 0.01, 0.35).round(5),
            }
        )

    def items(self, merchants: pd.DataFrame) -> pd.DataFrame:
        """生成商品目录，并显式制造长尾和冷启动。

        商品大概率继承商家主营品类。价格采用 log-normal、热度采用 Zipf；若全部使用均匀
        分布，会严重低估真实召回系统处理头部与长尾的难度。
        """
        n = int(self.scale["items"])
        # 先采样已存在的商家索引，保证 item.merchant_id 外键完整。
        merchant_idx = self.rng.integers(0, len(merchants), size=n)
        merchant_ids = merchants["merchant_id"].to_numpy()[merchant_idx]
        categories = merchants["vertical"].to_numpy()[merchant_idx].copy()
        # 少量跨主营品类商品，防止 merchant vertical 完美泄漏 item category。
        cross_vertical = self.rng.random(n) < 0.18
        categories[cross_vertical] = self.rng.choice(CATEGORIES, int(cross_vertical.sum()))
        price = np.exp(self.rng.normal(3.2, 1.0, n)).clip(2, 2500)
        # 冷启动商品在观察窗口中途上架，不能出现在此前的候选集合中。
        cold = self.rng.random(n) < float(self.data_config["cold_item_rate"])
        available_offset = self.rng.integers(-365, 0, n)
        available_offset[cold] = self.rng.integers(0, int(self.scale["days"]), cold.sum())
        # Zipf 制造“少数爆款 + 大量长尾”；clip 避免极端值支配计算。
        popularity = self.rng.zipf(1.55, n).clip(1, 10000)
        return pd.DataFrame(
            {
                "item_id": self._ids("itm", n),
                "merchant_id": merchant_ids,
                "category": categories,
                "title": [
                    f"Synthetic {cat.title()} Product {i}" for i, cat in enumerate(categories)
                ],
                "price_usd": price.round(2),
                "quality_score": np.clip(self.rng.normal(0.72, 0.17, n), 0.05, 0.99).round(5),
                "inventory": self.rng.lognormal(4.2, 1.3, n).astype(int).clip(0, 10000),
                "popularity_prior": popularity,
                "available_from": self.start + pd.to_timedelta(available_offset, unit="D"),
                "is_cold_start": cold,
            }
        )

    def behavioral_tables(
        self, users: pd.DataFrame, items: pd.DataFrame, merchants: pd.DataFrame
    ) -> dict[str, pd.DataFrame]:
        """由推荐请求生成曝光、事件和交易事实表。

        先由旧 logging policy 决定展示什么，再根据用户、商品、位置和上下文决定行为。
        训练集只包含被旧策略曝光过的商品，因此天然存在 selection bias。
        """
        n_requests = int(self.scale["impressions"])
        slate = int(self.scale["slate_size"])
        n_rows = n_requests * slate

        # 第一层是一请求一行的上下文：用户、时间、入口和设备。
        request_ids = self._ids("req", n_requests)
        request_user_idx = self.rng.integers(0, len(users), n_requests)
        request_user = users.iloc[request_user_idx].reset_index(drop=True)
        seconds = self.rng.integers(0, int((self.end - self.start).total_seconds()), n_requests)
        request_ts = self.start + pd.to_timedelta(seconds, unit="s")
        request_surface = self.rng.choice(SURFACES, n_requests, p=[0.50, 0.25, 0.15, 0.10])
        request_device = self.rng.choice(DEVICES, n_requests, p=[0.38, 0.42, 0.20])

        # 第二层展开为一曝光位置一行：repeat 复制请求属性，tile 产生 1..slate 的位置。
        user_ids = np.repeat(request_user["user_id"].to_numpy(), slate)
        preferred = np.repeat(request_user["preferred_category"].to_numpy(), slate)
        affinity = np.repeat(request_user["price_affinity"].to_numpy(), slate)
        risk_score = np.repeat(request_user["risk_score"].to_numpy(), slate)
        event_ts = np.repeat(request_ts.to_numpy(), slate)
        positions = np.tile(np.arange(1, slate + 1), n_requests)

        # 旧 logging policy 被故意设计为有偏：62% 从用户偏好品类选，其余从全库选。
        # 新模型只能观察旧策略展示过的商品，所以必须记录 propensity 并保留探索流量。
        chosen_idx = self.rng.integers(0, len(items), n_rows)
        prefer_mask = self.rng.random(n_rows) < 0.62
        by_category = {
            cat: np.flatnonzero(items["category"].to_numpy() == cat) for cat in CATEGORIES
        }
        for category in CATEGORIES:
            mask = prefer_mask & (preferred == category)
            pool = by_category[category]
            if len(pool):
                chosen_idx[mask] = self.rng.choice(pool, int(mask.sum()))
        item_rows = items.iloc[chosen_idx].reset_index(drop=True)
        merchant_quality = (
            merchants.set_index("merchant_id")["quality_score"]
            .reindex(item_rows["merchant_id"])
            .to_numpy()
        )

        # 将异数量级的价格压缩到近似 0..1，再组合隐藏的真实响应函数。
        price_norm = np.log1p(item_rows["price_usd"].to_numpy()) / np.log(2501)
        preference_match = (item_rows["category"].to_numpy() == preferred).astype(float)
        position_bias = 1.0 / np.log2(positions + 1.0)
        surface = np.repeat(request_surface, slate)
        device = np.repeat(request_device, slate)
        available = pd.to_datetime(item_rows["available_from"], utc=True).to_numpy() <= event_ts
        in_stock = item_rows["inventory"].to_numpy() > 0

        # 点击同时受相关性、位置、质量、热度、价格与 surface 影响。只看全局 AUC 时，
        # 模型很容易把 position/popularity 误当成用户兴趣。
        click_logit = (
            -3.0
            + 1.25 * preference_match
            + 1.15 * position_bias
            + 0.7 * item_rows["quality_score"].to_numpy()
            + 0.35 * np.log1p(item_rows["popularity_prior"].to_numpy())
            - 1.0 * np.abs(price_norm - affinity)
            + 0.18 * (surface == "search")
        )
        click_prob = self._sigmoid(click_logit) * available * in_stock
        clicked = self.rng.random(n_rows) < click_prob
        # 漏斗约束：未点击不能加购，未加购不能在本次模拟中购买。
        cart_prob = clicked * self._sigmoid(-1.8 + 1.1 * preference_match + 0.9 * merchant_quality)
        carted = self.rng.random(n_rows) < cart_prob
        purchase_prob = carted * self._sigmoid(
            -2.1 + 1.0 * merchant_quality - 0.9 * risk_score - 0.45 * price_norm
        )
        purchased = self.rng.random(n_rows) < purchase_prob

        # propensity 近似旧策略产生该曝光的概率；下限防止 IPS 权重爆炸。
        propensity = np.clip(
            0.62 * preference_match + 0.28 * position_bias + 0.10 / len(items), 1e-5, 1.0
        )
        impressions = pd.DataFrame(
            {
                "request_id": np.repeat(request_ids, slate),
                "user_id": user_ids,
                "item_id": item_rows["item_id"].to_numpy(),
                "merchant_id": item_rows["merchant_id"].to_numpy(),
                "event_ts": event_ts,
                "ingest_ts": event_ts,
                "position": positions,
                "surface": surface,
                "device": device,
                "logging_policy": "synthetic_popularity_v1",
                "propensity": propensity.round(6),
                "was_clicked": clicked,
                "was_carted": carted,
                "was_purchased": purchased,
            }
        )
        # event_ts 是行为发生时间，ingest_ts 是仓库收到时间，二者不能混用。
        # 指数分布表达“多数很快、少数很晚”，并限制最大迟到为 72 小时。
        delay = self.rng.exponential(3.5, n_rows).clip(0, 72)
        late = self.rng.random(n_rows) < float(self.data_config["late_event_rate"])
        impressions["ingest_ts"] = pd.to_datetime(
            impressions["event_ts"], utc=True
        ) + pd.to_timedelta(np.where(late, delay, self.rng.uniform(0, 0.08, n_rows)), unit="h")

        events = self._events_from_impressions(impressions)
        transactions = self._transactions(impressions, item_rows, merchants)
        return {"impressions": impressions, "events": events, "transactions": transactions}

    def _events_from_impressions(self, impressions: pd.DataFrame) -> pd.DataFrame:
        """把宽表 outcome 展开为接近真实埋点的 append-only 事件流。

        生产中点击/购买标签应由事件按稳定业务键关联得到。展开后可练习去重、迟到事件、
        watermark 和流式特征，而不是依赖教学宽表里的便利标签列。
        """
        base_cols = ["request_id", "user_id", "item_id", "merchant_id", "event_ts", "ingest_ts"]
        frames = []
        event_specs = [
            ("impression", np.ones(len(impressions), dtype=bool), 0),
            ("click", impressions["was_clicked"].to_numpy(), 4),
            ("add_to_cart", impressions["was_carted"].to_numpy(), 35),
            ("purchase", impressions["was_purchased"].to_numpy(), 240),
        ]
        for event_type, mask, mean_seconds in event_specs:
            frame = impressions.loc[mask, base_cols].copy()
            if mean_seconds:
                # 下游动作必须晚于曝光；不同动作使用不同的平均等待时间。
                offset = self.rng.exponential(mean_seconds, len(frame))
                frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True) + pd.to_timedelta(
                    offset, unit="s"
                )
                frame["ingest_ts"] = pd.to_datetime(frame["ingest_ts"], utc=True) + pd.to_timedelta(
                    offset, unit="s"
                )
            frame["event_type"] = event_type
            frames.append(frame)
        events = pd.concat(frames, ignore_index=True)
        events.insert(0, "event_id", self._ids("evt", len(events)))
        # 不在原始层删除 bot：保留事实，在样本层过滤，才能审计过滤影响。
        events["is_bot"] = self.rng.random(len(events)) < float(self.data_config["bot_rate"])

        # 传输重试会有新 event_id，却代表同一业务事件；按 event_id 去重是不够的。
        duplicate_n = int(len(events) * float(self.data_config["duplicate_rate"]))
        if duplicate_n:
            duplicates = events.sample(duplicate_n, random_state=int(self.config["seed"])).copy()
            duplicates["event_id"] = self._ids("retry", duplicate_n)
            duplicates["ingest_ts"] = pd.to_datetime(
                duplicates["ingest_ts"], utc=True
            ) + pd.Timedelta(seconds=30)
            duplicates["is_retry"] = True
            events["is_retry"] = False
            events = pd.concat([events, duplicates], ignore_index=True)
        else:
            events["is_retry"] = False
        return events

    def _transactions(
        self, impressions: pd.DataFrame, item_rows: pd.DataFrame, merchants: pd.DataFrame
    ) -> pd.DataFrame:
        """为购买曝光生成支付生命周期以及延迟风险结果。

        授权/捕获不是最终成功：退款会在 1–14 天后、拒付会在 7–60 天后到达，所以 risk
        标签必须等待成熟窗口，否则近期交易会被系统性地误标为安全。
        """
        mask = impressions["was_purchased"].to_numpy()
        purchases = impressions.loc[mask].reset_index(drop=True)
        selected_items = item_rows.loc[mask].reset_index(drop=True)
        n = len(purchases)
        if not n:
            # 空日也返回稳定 schema，使下游无需为“零交易”编写特殊分支。
            return pd.DataFrame(
                columns=[
                    "transaction_id",
                    "request_id",
                    "user_id",
                    "item_id",
                    "merchant_id",
                    "authorized_ts",
                    "captured_ts",
                    "amount_usd",
                    "margin_usd",
                    "refunded_ts",
                    "chargeback_ts",
                    "final_status",
                ]
            )
        # 授权晚于推荐行为，捕获又晚于授权；归因时不能互换这些时间。
        authorized = pd.to_datetime(purchases["event_ts"], utc=True) + pd.to_timedelta(
            self.rng.exponential(5, n), unit="m"
        )
        refunded = self.rng.random(n) < float(self.data_config["refund_rate"])
        # 简化模型让退款与拒付互斥，保证每笔交易只有一个 final_status。
        chargeback = (~refunded) & (self.rng.random(n) < float(self.data_config["chargeback_rate"]))
        margin_rate = (
            merchants.set_index("merchant_id")["margin_rate"]
            .reindex(purchases["merchant_id"])
            .to_numpy()
        )
        frame = pd.DataFrame(
            {
                "transaction_id": self._ids("txn", n),
                "request_id": purchases["request_id"],
                "user_id": purchases["user_id"],
                "item_id": purchases["item_id"],
                "merchant_id": purchases["merchant_id"],
                "authorized_ts": authorized,
                "captured_ts": authorized + pd.to_timedelta(self.rng.uniform(1, 90, n), unit="m"),
                "amount_usd": selected_items["price_usd"].to_numpy(),
                "margin_usd": (selected_items["price_usd"].to_numpy() * margin_rate).round(2),
                "refunded_ts": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]"),
                "chargeback_ts": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]"),
                "final_status": np.where(
                    refunded, "refunded", np.where(chargeback, "chargeback", "settled")
                ),
            }
        )
        # 保存结果发生时间，而不只保存最终状态，才能构造 point-in-time 正确的标签。
        frame.loc[refunded, "refunded_ts"] = authorized[refunded] + pd.to_timedelta(
            self.rng.uniform(1, 14, refunded.sum()), unit="D"
        )
        frame.loc[chargeback, "chargeback_ts"] = authorized[chargeback] + pd.to_timedelta(
            self.rng.uniform(7, 60, chargeback.sum()), unit="D"
        )
        return frame

    def generate(self) -> dict[str, pd.DataFrame]:
        """按外键依赖顺序生成所有表，并注入可控的非关键字段缺失。"""
        users = self.users()
        merchants = self.merchants()
        items = self.items(merchants)
        behavioral = self.behavioral_tables(users, items, merchants)
        missing_rate = float(self.data_config.get("missing_rate", 0.0))
        if missing_rate:
            # 只污染非契约必需字段；否则数据会在第一道 gate 就完全不可用。
            item_missing = self.rng.random(len(items)) < missing_rate
            impression_missing = self.rng.random(len(behavioral["impressions"])) < missing_rate
            items.loc[item_missing, "title"] = None
            behavioral["impressions"].loc[impression_missing, "device"] = None
        return {"users": users, "merchants": merchants, "items": items, **behavioral}

    def write(self, output_dir: str | Path) -> dict[str, Any]:
        """以压缩 Parquet 写表，并在 manifest 中记录规模与契约检查。

        Parquet 能保留类型和支持列裁剪，更接近离线数仓。15M profile 应把写入层替换为
        Spark/Beam 分区写出，而保持表的业务语义不变。
        """
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        tables = self.generate()
        manifest: dict[str, Any] = {"seed": int(self.config["seed"]), "tables": {}}
        for name, frame in tables.items():
            path = output / f"{name}.parquet"
            frame.to_parquet(path, index=False, compression="zstd")
            manifest["tables"][name] = {"rows": len(frame), "path": str(path)}
        # 消费者可先读取小型 manifest，再决定是否接收本批大表。
        manifest["contract_violations"] = validate_all(tables)
        with (output / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        return manifest

    @staticmethod
    def _sigmoid(value: np.ndarray) -> np.ndarray:
        """将隐藏线性分数映射成概率，并裁剪输入防止指数溢出。"""
        return 1.0 / (1.0 + np.exp(-np.clip(value, -30, 30)))

    @staticmethod
    def _market_weights(size: int) -> np.ndarray:
        """制造不均衡市场规模，迫使评估阶段按 market 分 slice。"""
        raw = np.linspace(size, 1, size, dtype=float)
        return raw / raw.sum()
