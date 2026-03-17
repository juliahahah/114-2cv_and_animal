#include "integrator.h"

#include <vector>

namespace simulation {
// Factory
std::unique_ptr<Integrator> IntegratorFactory::CreateIntegrator(IntegratorType type) {
    switch (type) {
        case simulation::IntegratorType::ExplicitEuler:
            return std::make_unique<ExplicitEulerIntegrator>();
        case simulation::IntegratorType::ImplicitEuler:
            return std::make_unique<ImplicitEulerIntegrator>();
        case simulation::IntegratorType::MidpointEuler:
            return std::make_unique<MidpointEulerIntegrator>();
        case simulation::IntegratorType::RungeKuttaFourth:
            return std::make_unique<RungeKuttaFourthIntegrator>();
        case simulation::IntegratorType::PositionBasedDynamic:
            return std::make_unique<PositionBasedDynamicIntegrator>();
        default:
            throw std::invalid_argument("TerrainFactory::CreateTerrain : invalid TerrainType");
            break;
    }
    return nullptr;
}

//
// ExplicitEulerIntegrator
//

IntegratorType ExplicitEulerIntegrator::getType() { return IntegratorType::ExplicitEuler; }


void ExplicitEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#4-1: Explicit Euler
    float dt = particleSystem.deltaTime;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        for (int i = 0; i < jelly.getParticleNum(); i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f pos = p.getPosition();
            Eigen::Vector3f vel = p.getVelocity();
            Eigen::Vector3f acc = p.getAcceleration();

            p.setPosition(pos + dt * vel);
            p.setVelocity(vel + dt * acc);
            p.setForce(Eigen::Vector3f::Zero());
        }
    }
}

//
// ImplicitEulerIntegrator
//

IntegratorType ImplicitEulerIntegrator::getType() { return IntegratorType::ImplicitEuler; }

void ImplicitEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#4-2: Implicit Euler (semi-implicit / symplectic Euler)
    float dt = particleSystem.deltaTime;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        int n = jelly.getParticleNum();

        // V(n+1) = V(n) + dt * A(n)
        // X(n+1) = X(n) + dt * V(n+1)
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f vel = p.getVelocity();
            Eigen::Vector3f acc = p.getAcceleration();

            Eigen::Vector3f newVel = vel + dt * acc;
            p.setVelocity(newVel);
            p.setPosition(p.getPosition() + dt * newVel);
            p.setForce(Eigen::Vector3f::Zero());
        }
    }
}

//
// MidpointEulerIntegrator
//

IntegratorType MidpointEulerIntegrator::getType() { return IntegratorType::MidpointEuler; }

void MidpointEulerIntegrator::integrate(MassSpringSystem& particleSystem) {}

//
// RungeKuttaFourthIntegrator
//

IntegratorType RungeKuttaFourthIntegrator::getType() { return IntegratorType::RungeKuttaFourth; }

void RungeKuttaFourthIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#Bonus: Runge-Kutta 4th order
    const float dt = particleSystem.deltaTime;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        int n = jelly.getParticleNum();

        // 1. Backup original state
        std::vector<Eigen::Vector3f> origPos(n), origVel(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            origPos[i] = p.getPosition();
            origVel[i] = p.getVelocity();
        }

        // k1: evaluate at current state (forces already computed)
        std::vector<Eigen::Vector3f> k1v(n), k1a(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            k1v[i] = p.getVelocity();
            k1a[i] = p.getAcceleration();
        }

        // k2: move to t + dt/2 using k1
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            p.setPosition(origPos[i] + 0.5f * dt * k1v[i]);
            p.setVelocity(origVel[i] + 0.5f * dt * k1a[i]);
            p.setForce(Eigen::Vector3f::Zero());
        }
        particleSystem.computeJellyForce(jelly);

        std::vector<Eigen::Vector3f> k2v(n), k2a(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            k2v[i] = p.getVelocity();
            k2a[i] = p.getAcceleration();
        }

        // k3: move to t + dt/2 using k2
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            p.setPosition(origPos[i] + 0.5f * dt * k2v[i]);
            p.setVelocity(origVel[i] + 0.5f * dt * k2a[i]);
            p.setForce(Eigen::Vector3f::Zero());
        }
        particleSystem.computeJellyForce(jelly);

        std::vector<Eigen::Vector3f> k3v(n), k3a(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            k3v[i] = p.getVelocity();
            k3a[i] = p.getAcceleration();
        }

        // k4: move to t + dt using k3
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            p.setPosition(origPos[i] + dt * k3v[i]);
            p.setVelocity(origVel[i] + dt * k3a[i]);
            p.setForce(Eigen::Vector3f::Zero());
        }
        particleSystem.computeJellyForce(jelly);

        std::vector<Eigen::Vector3f> k4v(n), k4a(n);
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            k4v[i] = p.getVelocity();
            k4a[i] = p.getAcceleration();
        }

        // Final update: y(n+1) = yn + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            p.setPosition(origPos[i] + (dt / 6.0f) * (k1v[i] + 2.0f * k2v[i] + 2.0f * k3v[i] + k4v[i]));
            p.setVelocity(origVel[i] + (dt / 6.0f) * (k1a[i] + 2.0f * k2a[i] + 2.0f * k3a[i] + k4a[i]));
            p.setForce(Eigen::Vector3f::Zero());
        }
    }
}

IntegratorType PositionBasedDynamicIntegrator::getType() { return IntegratorType::PositionBasedDynamic; }

void PositionBasedDynamicIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#4-3: Position-Based Dynamics
    const float dt = particleSystem.deltaTime;
    const int solverIterations = 4;
    const float xsphFactor = 0.1f;

    // Plane terrain parameters (normal of -20 deg Z-rotation plane)
    const float planeAngle = 3.14159265358979f / 9.0f;  // 20 degrees
    const Eigen::Vector3f planeNormal(std::sin(planeAngle), std::cos(planeAngle), 0.0f);
    const Eigen::Vector3f planePos(0.0f, 0.0f, 0.0f);
    constexpr float eEPSILON = 0.01f;

    for (int jellyIdx = 0; jellyIdx < particleSystem.jellyCount; jellyIdx++) {
        Jelly& jelly = particleSystem.jellies[jellyIdx];
        int n = jelly.getParticleNum();

        // === Step 1: Prediction ===
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f newVel = p.getVelocity() + dt * p.getAcceleration();
            p.setVelocity(newVel);
            p.setPredictedPosition(p.getPosition() + dt * newVel);
            p.setForce(Eigen::Vector3f::Zero());
        }

        // === Step 2: Constraint Projection ===
        float cellSize = jelly.getLength() / (jelly.getNumAtEdge() - 1);
        float minDist = cellSize * 0.9f;
        float maxDist = cellSize * 1.1f;

        for (int iter = 0; iter < solverIterations; iter++) {
            // 2a. Terrain constraint (use predictedPosition)
            if (particleSystem.sceneIdx == 0) {
                for (int i = 0; i < n; i++) {
                    Particle& p = jelly.getParticle(i);
                    Eigen::Vector3f predPos = p.getPredictedPosition();
                    float dist = (predPos - planePos).dot(planeNormal);
                    if (dist < eEPSILON) {
                        p.setPredictedPosition(predPos + (eEPSILON - dist) * planeNormal);
                    }
                }
            }

            // 2b. Self collision / distance constraints
            for (int s = 0; s < jelly.getSpringNum(); s++) {
                Spring& spring = jelly.getSpring(s);
                int idA = spring.getSpringStartID();
                int idB = spring.getSpringEndID();
                Particle& pA = jelly.getParticle(idA);
                Particle& pB = jelly.getParticle(idB);

                Eigen::Vector3f posA = pA.getPredictedPosition();
                Eigen::Vector3f posB = pB.getPredictedPosition();
                Eigen::Vector3f diff = posA - posB;
                float dist = diff.norm();

                if (dist < 1e-8f) continue;

                if (dist < minDist) {
                    // Too close -> push apart symmetrically
                    Eigen::Vector3f correction = (minDist - dist) / 2.0f * diff.normalized();
                    pA.setPredictedPosition(posA + correction);
                    pB.setPredictedPosition(posB - correction);
                } else if (dist > maxDist && spring.getType() == Spring::SpringType::STRUCT) {
                    // Too far (struct only) -> pull together symmetrically
                    Eigen::Vector3f correction = (dist - maxDist) / 2.0f * diff.normalized();
                    pA.setPredictedPosition(posA - correction);
                    pB.setPredictedPosition(posB + correction);
                }
            }
        }

        // === Step 3: Velocity & Position Update + XSPH ===
        // 3a. Update velocity from constrained positions, then write position
        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            Eigen::Vector3f newVel = (p.getPredictedPosition() - p.getPosition()) / dt;
            p.setVelocity(newVel);
            p.setPosition(p.getPredictedPosition());
        }

        // 3b. XSPH velocity smoothing
        // Build adjacency list from springs
        std::vector<std::vector<int>> neighbors(n);
        for (int s = 0; s < jelly.getSpringNum(); s++) {
            Spring& spring = jelly.getSpring(s);
            neighbors[spring.getSpringStartID()].push_back(spring.getSpringEndID());
            neighbors[spring.getSpringEndID()].push_back(spring.getSpringStartID());
        }

        // Backup velocities (XSPH should use snapshot)
        std::vector<Eigen::Vector3f> velBackup(n);
        for (int i = 0; i < n; i++) {
            velBackup[i] = jelly.getParticle(i).getVelocity();
        }

        for (int i = 0; i < n; i++) {
            Particle& p = jelly.getParticle(i);
            float weightSum = 0.0f;
            Eigen::Vector3f velCorrection = Eigen::Vector3f::Zero();

            for (int j : neighbors[i]) {
                float dist = (p.getPosition() - jelly.getParticle(j).getPosition()).norm();
                if (dist < 1e-8f) continue;
                float w = 1.0f / dist;
                weightSum += w;
                velCorrection += w * (velBackup[j] - velBackup[i]);
            }

            if (weightSum > 0.0f) {
                p.setVelocity(velBackup[i] + xsphFactor * velCorrection / weightSum);
            }
        }
    }
}

}  // namespace simulation
