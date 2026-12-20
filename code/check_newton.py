"""Check the first three Newton excess orders using the analytic routing model."""

from decimal import Decimal, localcontext

from check_cubic import bernoulli_kl, logistic, routing_geometry, softplus


def routing_newton():
    # Only one effective direction. Both poles stay fixed, so the weight
    # alone varies. The hub logit is affine in this weight at any h > 0.
    with localcontext() as ctx:
        ctx.prec = 90
        p, slope, spread, mass = routing_geometry()
        source = (p / (1 - p)).ln()
        rows = []
        for i in range(1, 7):
            h = Decimal(10) ** (-i)
            z, radius = source + h * slope, h * spread
            low, high = z - radius, z + radius
            optimal = (softplus(high) - softplus(low)) / (2 * radius)
            optimum_logit = (optimal / (1 - optimal)).ln()
            minimax = bernoulli_kl(optimum_logit, low)
            row = [h]
            for power in (3, 5, 9):
                risk = max(bernoulli_kl(z, low), bernoulli_kl(z, high))
                row.append(mass * (risk - minimax) / h**power)
                prob = logistic(z)
                z += (optimal - prob) / (prob * (1 - prob))
            rows.append(tuple(row))
        return rows


if __name__ == "__main__":
    print("   h        LS / h^3      step 1 / h^5    step 2 / h^9")
    for row in routing_newton():
        print(f"{row[0]:.0e}   " + "   ".join(f"{excess:.8e}" for excess in row[1:]))
