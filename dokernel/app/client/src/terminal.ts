import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-500.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/inter/latin-700.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import '@fontsource/jetbrains-mono/latin-500.css';
import '@fontsource/jetbrains-mono/latin-700.css';
import '@fontsource/space-grotesk/latin-500.css';
import '@fontsource/space-grotesk/latin-600.css';
import '@fontsource/space-grotesk/latin-700.css';
import './styles/tokens.css';
import './styles/dokernel.css';
import './styles/app.css';
import { createApp } from 'vue';
import TerminalPage from './TerminalPage.vue';
import { installIcons } from './icons';

installIcons();
createApp(TerminalPage).mount('#app');
