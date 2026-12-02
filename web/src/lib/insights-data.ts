export const customerSegments = [
  {
    id: 0,
    customers: 338,
    title: "Higher spend, more late-night orders",
    profile: "Less frequent, higher-spending, less promotion-oriented, and more likely to order late at night.",
    action: "Align late-night availability and staffing with this segment's observed ordering pattern.",
    orderFrequency: 5.076,
    orderValue: 647.27,
    promoShare: 0.1501,
    lateNightShare: 0.4016,
  },
  {
    id: 1,
    customers: 842,
    title: "Lower spend, lower late-night share",
    profile: "Less frequent, lower-spending, less promotion-oriented, and less likely to order late at night.",
    action: "Test a controlled reactivation offer to increase repeat ordering and measure lift.",
    orderFrequency: 3.063,
    orderValue: 280.62,
    promoShare: 0.1008,
    lateNightShare: 0.0545,
  },
  {
    id: 2,
    customers: 620,
    title: "Frequent, promotion-oriented orders",
    profile: "More frequent, higher-spending, more promotion-oriented, and less likely to order late at night.",
    action: "Use targeted, capped promotions instead of blanket discounts and track incremental orders.",
    orderFrequency: 9.008,
    orderValue: 421.31,
    promoShare: 0.4508,
    lateNightShare: 0.0974,
  },
];

export const anomalyResults = [
  { method: "Z-score", flagged: 120, truePositives: 120, falsePositives: 0, precision: 1, recall: 1, f1: 1 },
  { method: "IQR", flagged: 156, truePositives: 120, falsePositives: 36, precision: 0.7692, recall: 1, f1: 0.8696 },
  {
    method: "Isolation Forest",
    flagged: 120,
    truePositives: 116,
    falsePositives: 4,
    precision: 0.9667,
    recall: 0.9667,
    f1: 0.9667,
  },
];

export const anomalyEvaluation = {
  totalOrders: 11_960,
  labelledAnomalies: 120,
};

export const recommenderResults = {
  ratings: 19_694,
  users: 2_996,
  restaurants: 80,
  sparsity: 0.917832,
  globalMeanRmse: 1.175105,
  itemBasedRmse: 1.00545,
  heldOutRatings: 3_939,
};

export const driftResults = {
  normalMaximumPsi: 0.004488,
  shiftedDistancePsi: 5.983866,
  shiftedWeatherPsi: 0.237578,
  shiftedRows: 2_392,
};
