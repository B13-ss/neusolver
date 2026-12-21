import firebaseRulesPlugin from '@firebase/eslint-plugin-security-rules';

export default [
  {
    ignores: ['dist/**/*', 'node_modules/**/*', 'docs/**/*', 'src/**/*', 'tests/**/*', 'assets/**/*', 'server.js', 'evrp.js', 'physics.js'],
  },
  firebaseRulesPlugin.configs['flat/recommended'],
];
