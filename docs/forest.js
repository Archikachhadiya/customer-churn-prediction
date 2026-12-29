// Runs the scikit-learn random forest in the browser. Mirrors churn/model.py and churn/policy.py.
const LEAF = 255;

export class Forest {
  constructor(spec, buffer) {
    const n = spec.sizes.reduce((a, b) => a + b, 0);
    this.value = new Float64Array(buffer, 0, n);
    this.right = new Uint16Array(buffer, n * 8, n);
    this.feature = new Uint8Array(buffer, n * 10, n);
    this.spec = spec;
  }

  encode(customer) {
    const { numeric, columns } = this.spec;
    const x = numeric.map(([name, mean, scale]) => Math.fround((customer[name] - mean) / scale));
    for (const [name, category] of columns) x.push(customer[name] === category ? 1 : 0);
    return x;
  }

  predict(customer) {
    const x = this.encode(customer);
    let start = 0;
    let total = 0;
    for (const size of this.spec.sizes) {
      let node = 0;
      let f;
      while ((f = this.feature[start + node]) !== LEAF) {
        node = x[f] <= this.value[start + node] ? node + 1 : this.right[start + node];
      }
      total += this.value[start + node];
      start += size;
    }
    return total / this.spec.sizes.length;
  }

  // Original prediction minus the average prediction with one feature swapped for other customers'.
  explain(customer, background, features) {
    const base = this.predict(customer);
    return features
      .map((name) => {
        // Customers share few distinct values, so predict once per value.
        const counts = new Map();
        for (const b of background) counts.set(b[name], (counts.get(b[name]) ?? 0) + 1);
        let sum = 0;
        for (const [v, k] of counts) sum += k * this.predict({ ...customer, [name]: v });
        return [name, base - sum / background.length];
      })
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  }
}

export function monthlyBill(customer, { intercept, terms }) {
  let total = intercept;
  for (const [key, amount] of Object.entries(terms)) {
    const [name, category] = key.split("=");
    if (customer[name] === category) total += amount;
  }
  return total;
}

export const offerProfit = (p, bill, a) => p * a.save_rate * a.months_kept * bill - a.offer_cost;
