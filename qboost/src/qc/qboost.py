import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize


class QBoost:
    def __init__(self, y_pred, y_target, num_classifiers, layers, reg_lambda):
        self.num_classifiers = num_classifiers
        self.y_target = np.asarray(y_target, dtype=float)
        # shape: [num_classifiers, len(y_target)]
        self.y_pred = np.asarray(y_pred, dtype=float)
        self.layers = layers
        self.reg_lambda = reg_lambda
        self.D = len(self.y_target)
        self.param_uc = ParameterVector(name="theta_uc", length=self.layers)
        self.param_um = ParameterVector(name="theta_um", length=self.layers)
        self.init_latent_vars()

    def init_latent_vars(self):
        rng = np.random.default_rng()
        self.gamma = rng.uniform(0, np.pi, size=self.layers)
        self.beta = rng.uniform(0, np.pi, size=self.layers)
        self.w = rng.binomial(1, 0.5, size=self.num_classifiers).astype(int)
        self.z = 1.0 - 2.0 * self.w

    def calc_cost_vec_mat(self):
        self.c = self.reg_lambda - (2.0 / self.D) * \
            (self.y_pred @ self.y_target)
        self.Q = (self.y_pred @ self.y_pred.T) / (self.D**2)

    def qubo_cost(self, w):
        w_vec = np.asarray(w, dtype=float)
        return float(w_vec.T @ self.Q @ w_vec + self.c.T @ w_vec)

    def get_cost(self):
        return self.qubo_cost(self.w)

    def calc_Hcost_vec_mat(self):
        diag_q = np.diag(self.Q)
        off_diag_row_sum = np.sum(self.Q, axis=1) - diag_q

        self.h = -0.5 * (self.c + diag_q) - 0.5 * off_diag_row_sum
        self.J = 0.5 * self.Q

    def ising_cost_from_z(self, z):
        s1 = np.sum(self.h * z)
        s2 = 0.0
        for i in range(self.num_classifiers):
            for j in range(i):
                s2 += self.J[i][j] * z[i] * z[j]
        return float(s1 + s2)

    def append_Uc(self, qc, layer):
        for i in range(self.num_classifiers):
            qc.rz(2 * self.param_uc[layer] * self.h[i], i)

        for i in range(self.num_classifiers):
            for j in range(i):
                qc.cx(i, j)
                qc.rz(2 * self.param_uc[layer] * self.J[i][j], j)
                qc.cx(i, j)

    def append_Um(self, qc, layer):
        for i in range(self.num_classifiers):
            qc.rx(2 * self.param_um[layer], i)

    def get_circuit(self):
        qc = QuantumCircuit(self.num_classifiers)
        qc.h(range(self.num_classifiers))
        for k in range(self.layers):
            self.append_Uc(qc, k)
            self.append_Um(qc, k)
        qc.measure_all()
        return qc

    def bind_params(self, qc, gamma, beta):
        param_map = {p: float(v) for p, v in zip(self.param_uc, gamma)}
        param_map.update({p: float(v) for p, v in zip(self.param_um, beta)})
        return qc.assign_parameters(param_map)

    def sample_counts(self, qc, simulator, gamma, beta, shots):
        bound_qc = self.bind_params(qc, gamma, beta)
        return simulator.run(bound_qc, shots=shots).result().get_counts()

    def expected_hcost(self, qc, simulator, params_vec, shots):
        gamma = params_vec[: self.layers]
        beta = params_vec[self.layers:]
        counts = self.sample_counts(qc, simulator, gamma, beta, shots)

        exp_cost = 0.0
        for bitstring, count in counts.items():
            # Qiskit bitstrings are big-endian; reverse to index qubit 0..n-1
            w_sample = np.array([int(b) for b in bitstring[::-1]], dtype=int)
            z_sample = 1.0 - 2.0 * w_sample
            exp_cost += (count / shots) * self.ising_cost_from_z(z_sample)

        return float(exp_cost), counts

    def optimizer(self, qc, simulator, shots=1024, method="COBYLA", maxiter=50):
        x0 = np.concatenate([self.gamma, self.beta])
        last_counts = {}

        def objective(x):
            nonlocal last_counts
            cost, counts = self.expected_hcost(qc, simulator, x, shots)
            last_counts = counts
            return cost

        res = minimize(
            objective,
            x0=x0,
            method=method,
            options={"maxiter": maxiter},
        )

        self.gamma = res.x[: self.layers]
        self.beta = res.x[self.layers:]
        if not last_counts:
            last_counts = self.sample_counts(
                qc, simulator, self.gamma, self.beta, shots)

        return res, last_counts

    def run_algo(self, shots=1024, opt_maxiter=50):
        self.calc_cost_vec_mat()
        self.calc_Hcost_vec_mat()

        qc = self.get_circuit()
        simulator = AerSimulator()

        best_cost = self.get_cost()
        best_w = self.w.copy()

        _, counts = self.optimizer(
            qc, simulator, shots=shots, maxiter=opt_maxiter)

        for bitstring in counts:
            candidate_w = np.array([int(b)
                                   for b in bitstring[::-1]], dtype=int)
            cost = self.qubo_cost(candidate_w)
            if cost < best_cost:
                best_cost = cost
                best_w = candidate_w.copy()

        self.w = best_w
        self.z = 1.0 - 2.0 * self.w
        return best_cost, best_w

    def predict_scores(self, X_pred):
        # shape: [num_classifiers, num_samples]
        X_pred = np.asarray(X_pred, dtype=float)
        return self.w @ X_pred

    def predict_labels(self, X_pred, threshold=0.0):
        scores = self.predict_scores(X_pred)
        return (scores >= threshold).astype(int)
