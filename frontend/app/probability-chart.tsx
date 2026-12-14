"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function ProbabilityChart({
  items,
}: {
  items: { name: string; value: number }[];
}) {
  const data = items.filter((item) => Number.isFinite(item.value));
  if (!data.length) return <p>No measured prediction changes were supplied.</p>;
  return (
    <figure
      className="w-full min-w-0"
      aria-label="Observed prediction change rates"
    >
      <figcaption>
        Observed prediction change rates; exact values appear in the stress
        table.
      </figcaption>
      <div
        style={{ width: "100%", height: Math.max(220, 40 * data.length + 40) }}
      >
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            accessibilityLayer
            data={data}
            layout="vertical"
            margin={{ top: 8, right: 20, left: 0, bottom: 12 }}
          >
            <CartesianGrid strokeDasharray="3 3" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 1]}
              tickFormatter={(value) => `${Math.round(value * 100)}%`}
              tick={{ fontSize: 14 }}
            />
            <YAxis
              type="category"
              dataKey="name"
              width={166}
              tick={{ fontSize: 14 }}
            />
            <Tooltip
              formatter={(value) => [
                `${(Number(value) * 100).toFixed(1)}%`,
                "Prediction changes",
              ]}
            />
            <Bar dataKey="value" fill="#12685d" isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}
