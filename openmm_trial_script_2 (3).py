from openmm import *
from openmm.app import *
from openmm.unit import *
import numpy as np


class VelocityReporter(object):
    def __init__(self, file, reportInterval, topology):
        self._file = open(file, 'w')
        self._reportInterval = reportInterval
        self._num_atoms = topology.getNumAtoms()
        self._frame = 0

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return (steps, False, True, False, False, None)

    def report(self, simulation, state):
        velocities = state.getVelocities(asNumpy=True)
        v = velocities.value_in_unit(nanometer / picosecond)
        self._file.write(f" Frame {self._frame}\n")
        self._file.write(f" Step {simulation.currentStep}\n")
        self._file.write(f" NumAtoms {self._num_atoms}\n")
        np.savetxt(self._file, v, fmt="%.6f")
        self._file.write("\n")
        self._file.flush()
        self._frame += 1


def simulation(path, file_name, resume, resNum):

    # General simulation settings
    steps = 250000000
    equilibrationSteps = 5000000

    platform = Platform.getPlatformByName('CUDA')
    platformProperties = {'Precision': 'single'}

    nonbondedMethod = PME
    nonbondedCutoff = 1.0 * nanometers
    ewaldErrorTolerance = 0.0005
    constraints = HBonds
    rigidWater = True
    constraintTolerance = 0.000001
    hydrogenMass = 1.5 * amu
    dt = 0.002 * picoseconds
    temperature = 300 * kelvin
    friction = 1.0 / picosecond
    pressure = 1.0 * atmospheres
    barostatInterval = 100
    forcefield = ForceField('amber14-all.xml', 'amber14/tip3p.xml')

    if resume == 0:
        # ---- Fresh start ----
        dcdReporter = DCDReporter(f'trajectory_{file_name}.dcd', 25000)
        dataReporter = StateDataReporter(
            f'log_{file_name}.txt', 1000, totalSteps=steps,
            step=True, speed=True, potentialEnergy=True, kineticEnergy=True,
            totalEnergy=True, volume=True, temperature=True, separator='\t')
        equilReporter = StateDataReporter(
            f'log_equilibrium_{file_name}.txt', 1000, totalSteps=steps,
            step=True, speed=True, potentialEnergy=True, kineticEnergy=True,
            totalEnergy=True, volume=True, temperature=True, separator='\t')
        checkpointReporter = CheckpointReporter(f'checkpoint_{file_name}.chk', 10000)

        pdb = PDBFile(path)
        topology = pdb.topology
        positions = pdb.positions

        seed = np.random.randint(1, 2 ** 16 - 1)
        print(f"Using random seed: {seed}")
        with open(f"seed_{file_name}.txt", "w") as f:
            f.write(str(seed))

        system = forcefield.createSystem(
            topology, nonbondedMethod=nonbondedMethod,
            nonbondedCutoff=nonbondedCutoff, constraints=constraints,
            rigidWater=rigidWater, ewaldErrorTolerance=ewaldErrorTolerance,
            hydrogenMass=hydrogenMass)

        # FIX: Keep a direct reference to the barostat so we can disable/enable
        # it for NVT/NPT switching without calling the non-existent removeForce().
        barostat = MonteCarloBarostat(pressure, temperature, barostatInterval)
        barostat.setRandomNumberSeed(seed)
        system.addForce(barostat)

        integrator = LangevinMiddleIntegrator(temperature, friction, dt)
        integrator.setConstraintTolerance(constraintTolerance)
        integrator.setRandomNumberSeed(seed)

        sim = Simulation(topology, system, integrator, platform, platformProperties)
        sim.context.setPositions(positions)

        print('Performing energy minimization...')
        sim.minimizeEnergy()

        simulate(
            file_name, sim, equilibrationSteps,
            equilReporter, dcdReporter, dataReporter,
            checkpointReporter, steps, system, barostat,
            temperature, pressure, barostatInterval, seed, resume=False)

    elif resume == 1:
        # ---- Resume from checkpoint ----
        dcdReporter = DCDReporter(f'trajectory_{file_name}_resume_{resNum}.dcd', 25000)
        dataReporter = StateDataReporter(
            f'log_{file_name}_resume_{resNum}.txt', 1000, totalSteps=steps,
            step=True, speed=True, potentialEnergy=True, kineticEnergy=True,
            totalEnergy=True, volume=True, temperature=True, separator='\t')
        checkpointReporter = CheckpointReporter(
            f'checkpoint_{file_name}_{resNum}.chk', 10000)

        pdb = PDBFile(f"{file_name}.pdb")
        topology = pdb.topology

        system = forcefield.createSystem(
            topology, nonbondedMethod=nonbondedMethod,
            nonbondedCutoff=nonbondedCutoff, constraints=constraints,
            rigidWater=rigidWater, ewaldErrorTolerance=ewaldErrorTolerance,
            hydrogenMass=hydrogenMass)

        # FIX: Persist the barostat reference for NVT/NPT control; also set a
        # seed for reproducibility (was missing in the original resume path).
        resume_seed = np.random.randint(1, 2 ** 16 - 1)
        barostat = MonteCarloBarostat(pressure, temperature, barostatInterval)
        barostat.setRandomNumberSeed(resume_seed)
        system.addForce(barostat)

        integrator = LangevinMiddleIntegrator(temperature, friction, dt)
        integrator.setConstraintTolerance(constraintTolerance)

        sim = Simulation(topology, system, integrator, platform, platformProperties)

        print('Building system and loading checkpoint...')
        if resNum == 0:
            sim.loadCheckpoint(f'checkpoint_{file_name}.chk')
        else:
            pastval = int(resNum) - 1
            sim.loadCheckpoint(f'checkpoint_{file_name}_{pastval}.chk')

        # FIX: Skip equilibration entirely on resume — the system was already
        # equilibrated in the previous run. Jump straight to production.
        simulate(
            file_name, sim, equilibrationSteps=0,
            equilReporter=None, dcdReporter=dcdReporter,
            dataReporter=dataReporter, checkpointReporter=checkpointReporter,
            steps=steps, system=system, barostat=barostat,
            temperature=temperature, pressure=pressure,
            barostatInterval=barostatInterval, seed=resume_seed, resume=True)


def simulate(file_name, simulation, equilibrationSteps,
             equilReporter, dcdReporter, dataReporter,
             checkpointReporter, steps, system, barostat,
             temperature, pressure, barostatInterval, seed, resume):

    dt = 0.002 * picoseconds

    # -------------------------
    # NVT EQUILIBRATION
    # -------------------------
    # Skipped entirely on resume — checkpoint already carries a fully
    # equilibrated NPT state, so re-equilibrating wastes ~10M steps.
    if not resume and equilibrationSteps > 0:
        print('Running NVT equilibration...')
        simulation.context.setVelocitiesToTemperature(temperature, seed)

        # FIX: OpenMM has no system.removeForce(). Instead, disable the
        # barostat by setting its update frequency to 0 (NVT), then restore
        # it afterwards (NPT). Both transitions need reinitialize() so the
        # context picks up the parameter change.
        barostat.setFrequency(0)
        simulation.context.reinitialize(preserveState=True)

        simulation.reporters.append(equilReporter)
        simulation.step(equilibrationSteps)

        # FIX: Clear reporters before the next phase so equilReporter does not
        # keep writing into the equilibrium log during NPT and production.
        simulation.reporters.clear()

        # -------------------------
        # NPT EQUILIBRATION
        # -------------------------
        print('Running NPT equilibration...')
        barostat.setFrequency(barostatInterval)
        simulation.context.reinitialize(preserveState=True)

        simulation.step(equilibrationSteps)
        simulation.reporters.clear()

    # -------------------------
    # PRODUCTION
    # -------------------------
    print('Simulating production...')

    # Ensure barostat is active for production (matters if equilibration was
    # skipped on resume and barostat frequency was never explicitly set).
    barostat.setFrequency(barostatInterval)
    simulation.context.reinitialize(preserveState=True)

    simulation.reporters.append(dcdReporter)
    simulation.reporters.append(dataReporter)
    simulation.reporters.append(checkpointReporter)

    with open(f'{file_name}.pdb', 'w') as output:
        PDBFile.writeFile(
            simulation.topology,
            simulation.context.getState(getPositions=True).getPositions(),
            output)

    with open(f'system_{file_name}.xml', 'w') as output:
        output.write(XmlSerializer.serialize(system))

    # FIX: Do NOT override simulation.currentStep. On a fresh start it is
    # already 0 after minimization/equilibration. On a resume it holds the
    # step count restored from the checkpoint — overwriting it to 0 broke
    # the continuation and corrupted all step-dependent reporters.
    print(f'Starting production from step {simulation.currentStep}')
    simulation.step(steps)
    print(f'Finished at step {simulation.currentStep}')
