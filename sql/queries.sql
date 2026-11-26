-- Q1: Revenue by plan (successful recharges only)
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months,
    s.churned
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3: Ranking within a city by total successful recharge amount
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total,
    RANK() OVER (PARTITION BY city ORDER BY total DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id ASC) AS row_num
FROM subscriber_totals;

-- Q4: Running total of successful recharges for subscriber TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date ASC, recharge_id ASC) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;