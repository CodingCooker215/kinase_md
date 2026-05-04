# Importing openmm
#import open
from openmm import *
from openmm.app import *
from openmm.unit import *

#resume=0 if first time; 1 if resuming previous simulation
#first rerun=0; second rerun=1; etc

import numpy as np

class VelocityReporter(object):
	def __init__(self, file, reportInterval, topology):
		self._file = open(file, 'w')
		self._reportInterval = reportInterval
		self._num_atoms = topology.getNumAtoms()
		self._frame =  0
	def describeNextReport(self, simulation):
		steps = self._reportInterval - simulation.currentStep % self._reportInterval
		return (steps, False, True, False, False, None)
	def report(self, simulation, state):
		velocities = state.getVelocities(asNumpy=True)
		v = velocities.value_in_unit(nanometer/picosecond)
		# Write frame header
		self._file.write(f" Frame {self._frame}\n")
		self._file.write(f" Step {simulation.currentStep}\n")
		self._file.write(f" NumAtoms {self._num_atoms}\n")

		# Write velocity array
		np.savetxt(self._file, v, fmt="%.6f")

		self._file.write("\n")  # blank line between frames
		self._file.flush()
		self._frame += 1

def simulation(path, file_name, resume, resNum):	
	#pdb = PDBFile('/users/jhwang85/sim2/AukB_k215r_t232d_64_128_19_11.pdb')
	
	#general setting information
	steps=250000000
	equilibrationSteps = 5000000
	
	platform = Platform.getPlatformByName('CUDA') ##maybe try to implement parallel computing to increase efficiency
	platformProperties = {'Precision': 'single'}

	
	#simulation settings
	nonbondedMethod = PME	
	nonbondedCutoff = 1.0*nanometers
	ewaldErrorTolerance = 0.0005
	constraints = HBonds
	rigidWater = True
	constraintTolerance = 0.000001
	hydrogenMass = 1.5*amu
	dt = 0.002*picoseconds
	temperature = 300*kelvin
	friction = 1.0/picosecond
	pressure = 1.0*atmospheres
	barostatInterval = 100
#	forcefield = ForceField('amber14-all.xml', 'amber14/phospaa10.xml')
	forcefield = ForceField('amber14-all.xml', 'amber14/tip3p.xml')

	if resume==0:
		dcdReporter = DCDReporter(f'trajectory_{file_name}.dcd', 25000)
		dataReporter = StateDataReporter(f'log_{file_name}.txt', 1000, totalSteps=steps, step=True, speed=True, potentialEnergy=True, kineticEnergy=True, 			 
				totalEnergy=True,volume=True,temperature=True, separator='\t')
		EqulibriumDataReporter = StateDataReporter(f'log_equilibrium_{file_name}.txt', 1000, totalSteps=steps, 
				step=True, speed=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,volume=True,temperature=True, separator='\t')
		pdb = PDBFile(path)
		checkpointReporter = CheckpointReporter(f'checkpoint_{file_name}.chk', 10000)
		
		#seed=np.
		#building system
		print('Building system...')
		topology = pdb.topology
		positions = pdb.positions
		#barostat = MonteCarloBarostat(pressure, temperature, barostatInterval)
		seed=np.random.randint(1, 2**16-1)
		system = forcefield.createSystem(topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff,
		    constraints=constraints, rigidWater=rigidWater, ewaldErrorTolerance=ewaldErrorTolerance, hydrogenMass=hydrogenMass)
		barostat=MonteCarloBarostat(pressure, temperature, barostatInterval)
		barostat.setRandomNumberSeed(seed)
		system.addForce(barostat)
		
		integrator = LangevinMiddleIntegrator(temperature, friction, dt)
		integrator.setConstraintTolerance(constraintTolerance)
		#seed=np.random.randint(1, 2**16-1)
		print(f"Using random seed: {seed}")
		integrator.setRandomNumberSeed(seed)
		#barostat.setRandomNumberSeed(seed)
		
		simulation = Simulation(topology, system, integrator, platform, platformProperties)
		simulation.context.setPositions(positions)
		# Minimize and Equilibrate
		print('Performing energy minimization...')
		with open(f"seed_{file_name}.txt", "w") as f:
    			f.write(str(seed))
		simulation.minimizeEnergy()
		simulate(0, file_name, simulation, equilibrationSteps, EqulibriumDataReporter, dcdReporter, dataReporter, checkpointReporter, steps, system, seed, resume=False)
	if resume==1:
		dcdReporter = DCDReporter(f'trajectory_{file_name}_resume_{resNum}.dcd', 25000)
		dataReporter = StateDataReporter(f'log_{file_name}_resume_{resNum}.txt', 1000, totalSteps=steps, step=True, speed=True, potentialEnergy=True, kineticEnergy=True, 		
				totalEnergy=True,volume=True,temperature=True, separator='\t')
		EqulibriumDataReporter = StateDataReporter(f'log_equilibrium_{file_name}_resume_{resNum}.txt', 1000, totalSteps=steps, 
				step=True, speed=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True,volume=True,temperature=True, separator='\t')	
		checkpointReporter = CheckpointReporter(f'checkpoint_{file_name}_{resNum}.chk', 10000)
		pdb=PDBFile(f"{file_name}.pdb")
		topology = pdb.topology
		positions = pdb.positions
		
		system = forcefield.createSystem(topology, nonbondedMethod=nonbondedMethod, nonbondedCutoff=nonbondedCutoff,
		    constraints=constraints, rigidWater=rigidWater, ewaldErrorTolerance=ewaldErrorTolerance, hydrogenMass=hydrogenMass)
		system.addForce(MonteCarloBarostat(pressure, temperature, barostatInterval))
		
		integrator = LangevinMiddleIntegrator(temperature, friction, dt)
		integrator.setConstraintTolerance(constraintTolerance)
		
		simulation = Simulation(topology, system, integrator, platform, platformProperties)
		##Don't need to reminimize b/c system already minimized from previous point-->should save some time?
		#building system for resuming simulation
		print('Building system...')
		if resNum==0: #first rerun
			simulation.loadCheckpoint(f'checkpoint_{file_name}.chk')
		else: #next reruns	
			pastval=int(resNum)-1
			simulation.loadCheckpoint(f'checkpoint_{file_name}_{pastval}.chk')
		simulate(0, file_name, simulation, equilibrationSteps, EqulibriumDataReporter, dcdReporter, dataReporter, checkpointReporter, steps, system,seed=None, resume=True )

def simulate(currStep, file_name, simulation, equilibrationSteps,
             EqulibriumDataReporter, dcdReporter, dataReporter,
             checkpointReporter, steps, system, seed, resume):

    dt = 0.002*picoseconds
    temperature = 300*kelvin
    friction = 1.0/picosecond
    pressure = 1.0*atmospheres
    barostatInterval = 100

    # -------------------------
    # NVT EQUILIBRATION
    # -------------------------
    print('Running NVT equilibration...')

    if not resume:
        simulation.context.setVelocitiesToTemperature(temperature, seed)

    # temporarily REMOVE barostat for NVT
    forces = {system.getForce(i).__class__.__name__: i for i in range(system.getNumForces())}
    if 'MonteCarloBarostat' in forces:
        barostat_index = forces['MonteCarloBarostat']
        barostat = system.getForce(barostat_index)
        system.removeForce(barostat_index)
        simulation.context.reinitialize(preserveState=True)

    simulation.reporters.append(EqulibriumDataReporter)
    simulation.step(equilibrationSteps)

    # -------------------------
    # NPT EQUILIBRATION
    # -------------------------
    print('Running NPT equilibration...')

    # add barostat back
    barostat = MonteCarloBarostat(pressure, temperature, barostatInterval)
    system.addForce(barostat)
    simulation.context.reinitialize(preserveState=True)

    simulation.step(equilibrationSteps)

    # -------------------------
    # PRODUCTION
    # -------------------------
    print('Simulating production...')

    simulation.reporters.append(dcdReporter)
    simulation.reporters.append(dataReporter)
    simulation.reporters.append(checkpointReporter)

    with open(f'{file_name}.pdb', 'w') as output:
        PDBFile.writeFile(
            simulation.topology,
            simulation.context.getState(getPositions=True).getPositions(),
            output
        )

    with open(f'system_{file_name}.xml', 'w') as output:
        output.write(XmlSerializer.serialize(system))

    simulation.currentStep = currStep
    simulation.step(steps)

    print(simulation.currentStep)



